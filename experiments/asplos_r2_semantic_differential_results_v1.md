# R2 semantic differential results v1

Status: **withdrawn as confirmatory; superseded by v1.1**

> **Correction, 2026-08-20:** v1 allowed unobserved fields to be coded
> `decision_relevant=false`, bypassing its own rule that missing natural linkage is
> unknown. Preserve the result below as development history. The corrected result
> is `experiments/asplos_r2_semantic_differential_results_v1_1.md`.

Date: 2026-08-20

Protocol freeze: commit `7e34096`  
Reducer freeze: commit `6e62b9e`  
Coding freeze: commit `9980cc4`

Machine result:
`experiments/asplos_r2_semantic_differential_result_v1.json`.

## 1. Verdict

The mechanical reducer reports:

```text
DEFER_S_EXPLICIT
r3_authorized = false
unknown_relevant = []
unmatched_relevant = []
```

Neither frozen operator unit contains a source-supported physical residency/loading
decision that exact PyTorch storage/effect/guard information changes beyond the
strongest equal-trust explicit controller.

## 2. What matched

For Alibaba diffusion serving, the natural action is already expressed over base
model, LoRA and ControlNet identities. The trace and serving systems distinguish
those components; MLoRA shares the base explicitly and SwiftDiffusion prefetches
explicit add-ons. A content/version-complete controller with measured bytes and
load latency makes the decision-relevant identity distinction without Djinn.

For the Roboflow workflow incident, the natural action is already expressed over
model/version blocks in an explicit workflow graph. The requested remedies are
prewarming, pinning, asynchronous loading, active-use protection and hysteresis for
those blocks. Exact content/version binding repairs a name-only cache, but is not a
PyTorch-specific action differential.

## 3. What did not count

Tied/shared storage, storage-granularity versions, mutation effects and compiled
guard validity are real correctness concerns. They did not count because neither
source linked them to its observed cache/residency outcome. Synthetic plants can
show that these fields matter in a constructed program; they cannot establish that
they distinguish the two natural operator actions.

Likewise, the architecture-neutral 12/18 phase result is not a differential. Public
components make phase movement possible, but they also give explicit offload and
profile controllers the same boundary.

## 4. Scope of the result

This result means:

- the current immutable-residency action does not pass R2;
- no ring rewrite, Tensor Process integration, scheduler, remote performance
  campaign or positive ASPLOS claim is authorized from it; and
- the original OSDI vision remains a research destination, not evidence that this
  action is novel or useful.

It does **not** mean that PyTorch semantics are universally irrelevant. A new action
could reopen only with independently frozen operator evidence showing a natural
decision that explicit component identity/bytes/telemetry cannot make correctly.
That is new evidence, not a third convenient workload search.

The separate H-SEB study reached the complementary local result: exact storage and
effect semantics can change a safety classification, but an explicit PyTorch
baseline matched that classification and transform coverage failed on P3. It also
does not authorize integration.

## 5. Senior-research interpretation

Djinn currently has valuable ingredients—transparent remote PyTorch capture,
alias-aware continuation encoding, exact identity machinery, transactional state
publication and an executable Tensor Process specification. The missing quantity
is a causal system action that those ingredients uniquely enable for a real
operator population. Adding more infrastructure before finding that action would
increase mechanism volume without strengthening the paper.
