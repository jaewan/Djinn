# Application-value assessment after R9-F/H, during R9-I

This is a subordinate evidence/decision assessment, not another execution plan.
Master-plan §14.21 governs. No task-quality threshold, fresh application campaign,
new precision policy or publication acceptance is selected by this document.

## What the current operation actually answers

The frozen cases are 16 controlled name-swapped prompts from eight name pairs:
"When A and B went to the store, B gave a drink to" and its swapped counterpart.
`native_quality.cases()` supplies these fixtures; the sealed R9 scopes contain
actual tokenizer IDs. This is an IOI-shaped controlled stimulus, not a replay of
an entire published application benchmark or a human analysis trace.

The operation captures the corrupted recipient's complete continuation state
and the clean donor's final-position hidden slice. At each of three cuts it
evaluates identity, all-channel donor replacement and first-half replacement.
The reported scalar intervention effect is:

`E = (logit[A] - logit[B])_patched - (logit[A] - logit[B])_identity`.

An exact full-output oracle checks correct implementation of this specified
operation. It does not establish that the model solves the original task, that
the intervention identifies a causal circuit, or that a tiny nonzero E is a
scientifically resolved effect. All-channel replacement is a specified operation,
not a discovered sparse explanation.

Native task errors do not automatically disqualify an interpretability workload:
an analyst may legitimately investigate why a model fails. Neither pairwise name
preference nor top-1 accuracy is a universal acceptance rule here. The missing
requirement is what the analyst must learn or change, not an invented demand that
every original prompt be answered correctly.

## What is already established, without a new application experiment

Sources: `RESULTS_R9F_20260907.md`, `analysis_endpoint.py`, `precision_audit.py`,
`nnsight_backend.py`, `C3_REUSE_ASSESSMENT.md`, and their named sealed captures.

- Current public continuation has a real consumer of persistent state and the
  full/suffix execution descriptor. Independent output/traffic checks qualify
  the mechanism under its named-model, single-sequence, eager-inference scope.
- R9-F2 already implemented a cheaper local known-in-advance endpoint: charge
  donor and recipient capture, reuse the captured identity output, omit synthetic
  B, evaluate two interventions, then close. Actual two-copy batching shares a
  suffix weight pass. It is not a public Djinn-versus-NNsight result.
- On the original all-case matrix, FP16 serial versus two-copy changes effect
  signs (including zero) in 13/0/0 GPT-2 and 9/1/0 OPT effects across their cuts.
  Serial FP16 itself has weak sign changes versus the more precise suffix.
  Exact serial FP16 agreement is therefore not an adequate definition of causal
  truth or a reason to prohibit batching an offline analysis.
- FP32 suffix serial/two-copy agree on all 192 effect signs in that particular
  matrix, with small nonzero discrepancies. This starts from frozen FP16 state
  and promoted FP16 weights: it is not full-model high-precision ground truth,
  a certified error bound, or acceptance for fresh cases.
- The informed NNsight wrapper already retains CPU state by owner/handle and
  accepts independent later resume commands. Its restore cost is inside resume;
  a no-op park/compute response is not proof that restore work was omitted.

## Thought experiments and their consequences

| Analyst/workload requirement | Legal alternative | Consequence for Djinn |
|---|---|---|
| All cuts/updates are known before execution | Reuse identity and duplicate inputs; batch independent interventions subject to accepted numerical resolution | The fixed six-output lifecycle is a mechanism comparator, not minimum necessary application work |
| An external analyst genuinely chooses the next update later | Both services retain compatible state and accept another independent request | Advance batching is unavailable for unknown work, but the capable incumbent remains; interactivity alone does not differentiate Djinn |
| Two colleagues alternate operations on one shared model | Both current workers reuse one model while keeping owner-private state | A sharing benefit requires actual competing demand or measurable integration value; two owners and successful parking are insufficient |
| The analyst needs a result finer than the observed numerical sensitivity | Use an appropriately qualified precision/reference policy in both engines, or report unresolved results | Do not select easy cuts or widen epsilon after inspecting favorable outcomes |

No proprietary trace or production reliability certificate is required for a
bounded research PoC. A controlled schedule is acceptable when disclosed and
when its state/interaction requirements correspond to the proposed operation.
Artificial waiting, unnecessary retained tensors and disabled baseline reuse
are not substitutes for that requirement.

### Cheaper possibilities not yet implemented or measured

Following `analysis_endpoint.py` and the single-cut capture/reference hooks
reveals two further alternatives. They are engineering hypotheses, not pilot
results or reasons to change the ongoing six-output comparison:

- If only the donor hidden slice is required, a donor pass may terminate at the
  cut rather than compute unused final logits. The existing endpoint still
  requests a full donor pass. Any early-exit implementation must qualify hook
  cleanup, ring lifetimes and subsequent forwards; throwing out of a hook is not
  automatically a safe implementation.
- If the analyst knows several cuts in advance, one clean and one corrupted
  forward can in principle snapshot all requested cuts. The current endpoint
  captures one cut per episode and repeats those full passes across cuts.
  A multi-cut endpoint would need to account for every snapshot, original
  metadata, host/device placement, output requirement and intervention resume.
  It is not implemented or performance-qualified in either compared service.

Thus R9-F2 is a demonstrated **cheaper** endpoint, not a proof of minimum
application work. A ranking task spanning cuts must compare the complete analysis,
not simply sum independently repeated per-cut episodes when shared capture is
legal. Conversely, genuinely later unknown cuts may require another capture;
do not invent that information restriction to forbid the alternative. R9-I's
tail-placement dominance argument applies to its specified full/suffix requests,
not automatically to a workload that also introduces prefix-only donor passes.

## The next decision is small, but scientific

Before another application comparison, specify:

1. **Required conclusion:** direction of a donor intervention, ordering of
   candidate intervention locations, or a concrete model-behavior change.
   These are different tasks; ranking agreement is not implied by sign agreement.
2. **Resolution and unresolved-result handling:** what difference matters to the
   analyst, and what happens when the numerical evidence cannot resolve it.
   Do not derive this acceptance threshold from the present errors or wins.
3. **Information available at submission:** known-in-advance versus genuinely
   later external choice. Only the latter rules out advance batching; neither
   rules out baseline state retention or informed tail placement.

These are owner scientific selections, not missing engineering defaults.
An asynchronous question asks for the required conclusion while R9-I proceeds.
If no answer arrives, preserve the pending decision rather than inventing one.

After selection, freeze fresh confirmation cases before executing the comparison,
retain the existing adverse cases as development evidence, qualify each legal
algorithm at the selected output/resolution, and compare the cheapest capable
implementations under the same applicable resource ceiling. An unresolved result
is not silently discarded. A new numerical/reference campaign is conditional on
what the selected conclusion actually requires.

## What R9-I can and cannot change

The headroom/slot packet can improve implementation efficiency and determine how
much of the measured gap is caused by storage allocation/staging choices. It
cannot establish task success, useful private-state pressure, a unique capability,
or less integration effort. Enlarging Text at the expense of Data/Stack must not
be relabeled as improved shared-session capacity.

Keep the informed comparator and the existing C3 responsibility map. The next
research claim, if supported, must connect those responsibilities to a required
application outcome. No acceptance prediction follows from this assessment.

## Completed CPU reassessment (R9-I)

`artifacts/resubmission/20260908_r9i_application_value_v1` binds to the original
sealed scopes, native outputs and R9-F2 precision audit. It retains every case;
no new weights/GPU work or acceptance threshold is involved.

The descriptive ranking is **largest signed E toward name A**, not largest
absolute effect. All six variants select the same top cut in 32/32 case-update
decisions for GPT-2 and 32/32 for OPT. Complete ordering agrees in 28/32 and
27/32 respectively. Every top choice is the deepest tested cut: 9 or 39.
Top-to-second recorded gaps range 1.5625–9.5 for GPT-2 and 2.734375–8.859375 for
OPT. These are observed separations, not numerical error certificates.

Both models prefer the fixture-designated name over the alternative in all
16 clean and 16 corrupted prompts. GPT-2's full-vocabulary top-1 is also that
name in all cases; OPT's is in 11/16 clean and 5/16 corrupted cases. These
statistics use frozen native fp16 outputs, not newly computed fp64 ground truth.

This corrects a possible overreading of weak sign changes: they do not make the
top-cut choice unstable on this fixture. It does **not** show that always choosing
the deepest cut is a useful localization task, that all rankings/effect signs
are stable, or that these development cases constitute independent confirmation.
The owner has not selected this ranking definition as scientific acceptance.

R9-I's one-slot profile improves the fixed six-output mechanics episode by about
10–20% relative to fresh Djinn control and remains about 8% behind the informed
incumbent. That narrows an implementation gap. It does not resolve the application
selection above or remove the need to compare legal cheaper complete analyses.
