# Application feasibility — findings

Date 2026-09-06. **Calibration, not a performance result.** Single stream, no
comparator, no service objective. Nothing here approves a campaign.

Supersedes the first version of this file, which overstated its negative
conclusion from a harness that never exercised the stateful lifetime.

## Checkpoint

`Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`
(`qwen2`, constructible by the pinned transformers 4.44.2; 32,768 context;
4 KV heads / 28 query; 28 layers; bf16; 15 GB).

Chosen over `Mistral-7B-Instruct-v0.3` (8/32). The earlier justification --
"smaller KV is the conservative choice" -- is **withdrawn as a selection
principle**: neither large nor small KV should be the objective, and selection
should follow task quality and deployment relevance. The checkpoint stands on
task performance; there is no reason to reopen it. `Phi-3-mini-128k` was
excluded for being MHA (32/32); `Llama-3.1-8B-Instruct` is gated (HTTP 401).

## Fixture 1 — single-turn retrieved-document QA (classified as a control)

Five real git-tracked project documents, pinned by blob and sha256. Eight
questions whose answers were verified at build time to appear verbatim in their
cited document.

**Corrected grading.** The first grader accepted any expected substring anywhere
and the doc_id anywhere, so all of these passed:

    "67 is not the answer. CITATION: slotfix"
    "An unrelated close() method. CITATION: isolation"
    "I cannot explain capture. CITATION: review"

The third was not hypothetical: the real q7 answer quoted the CUDA-graph capture
*symptom* and never gave the cause the question asked for, and was scored
correct. `grade.py` now types questions factual/explanatory, requires factual
values to appear outside a negated clause, parses citations only from a
`CITATION:` line, and never auto-passes an explanatory question.

| | first report | corrected |
|---|---|---|
| grounded | 8/8 | **factual 6/6** |
| explanatory | (counted as passes) | **1 correct, 1 wrong** (q7) on manual review |
| citation | 8/8 | **5/8 well-formed**; 3 present but inline, i.e. format non-compliance |

This fixture is **single-turn retrieved-document QA** and is retained as a
**short-idle control**, not as the application.

## Fixture 2 — faithful multi-turn session (the one that matters)

`multiturn_session_probe.py` runs turn 1 from document A, measures the live KV
**from the cache tensors** at the moment a tool call would start, retrieves
document B in that context, then runs a follow-up.

Two fixture defects were found and fixed before the numbers below were taken:

* Term-overlap retrieval was biased toward the longest document -- all three
  conversations retrieved the 16.6 KB `baseline` record whatever the query, so
  the follow-up could not depend on the document it was meant to need. Scores
  are now length-normalised.
* "Did the follow-up use earlier context?" was tested by keyword echo, which is
  a weak proxy in both directions. Replaced by an **ablation**: run the identical
  follow-up with the session KV withheld and compare.

**Ablation result, correctly stated: withholding the session KV changed the
OUTPUT in 3 of 3 conversations. It did not show that retained history was
NEEDED in any of them.** The earlier claim that state was "load-bearing 3/3" is
**withdrawn**. Changing an answer is not improving it, and inspection of the
saved outputs shows:

* **c1** -- with context the model answers a *bandwidth* question with
  "110.3 / 109.4 ms/token", an unrelated decode-latency figure. Context changed
  the answer and made it wrong. Both arms wrong.
* **c2** -- retrieval returned `cotenancy`, not the intended `baseline`; neither
  arm supplies the requested Python version or VRAM total; the answer hit the
  96-token cap.
* **c3** -- both arms correctly report **1.0395x**. Different wording, same
  correct answer: history was not required.

The right test is whether retained history **enables a correct answer the
matched history-withheld condition cannot supply**. On this fixture that is
**0 of 3**.

| conv | live KV at tool call | seq len | tool interval (in session) | est. park+restore | ratio |
|---|---|---|---|---|---|
| c1 | 79.1 MiB | 1,446 | 1.44 ms | 7.8 ms | 0.19 |
| c2 | 62.7 MiB | 1,147 | 1.46 ms | 6.2 ms | 0.24 |
| c3 | 86.6 MiB | 1,583 | 1.23 ms | 8.5 ms | 0.14 |

### Defect in this probe: the pending-token boundary was violated

`multiturn_session_probe.py`'s hand-written generator returns the cache without
the last sampled token -- the same boundary the production path was qualified on
-- and the follow-up calls `gen(follow, past)` **without prepending it**.
Measured directly: turn-1 input 32 + generated 8 = 40 intended, KV covers 39;
after the follow-up the deficit persists at exactly 1 token.

So this harness bypassed a contract this project had already qualified and
tested, in a script written after those tests. The cache sizes and tool
durations below do not depend on the missing token and stand; **faithful
multi-turn semantics are not certified by this probe**, and it is not being
repaired, because the recommendation is to stop extending this fixture rather
than to make its story work.

## What this supports, and what it does not

**Supported.** These three native conversations retain roughly **63-87 MiB of
KV** during local searches lasting **1.2-1.5 ms**. Under the stated transfer
estimate that leaves poor opportunity to hide offload cost around *this* tool
call. That is enough to question further investment in this fixture -- it is not
a demonstration that the mechanism fails in general.

**Not supported, and explicitly not claimed:**

* park/restore here is **estimated** from a bandwidth measured elsewhere, assumes
  symmetric transfer, and excludes allocation, control and queueing cost. It is
  not a measured Qwen park/restore.
* "Idle must exceed park+restore" is a latency-hiding condition, **not the whole
  capacity argument**. It says nothing about memory pressure (with none, even
  long idles buy little), about accepting milliseconds of restore to avoid more
  queueing or recomputation, or about a session's off-device interval including
  time waiting behind other tenants' useful work.
* three conversations, one corpus, one model.

**Prior art that constrains the framing.** LMCache (arXiv:2510.09665) already
evaluates KV offloading on multi-round QA and document analysis. Substituting a
slower tool would therefore not by itself establish differentiation; the question
is whether reclaiming these bytes improves useful service outcomes against an
incumbent that can make similar placement decisions.

## Status of this candidate: CLOSED as the primary performance candidate

Retained as **calibration and short-tool evidence** with the corrected claims
above. Not promoted to the main performance campaign. No search for slower tools
or larger contexts to reverse the outcome.

Process note, recorded because it bears on how the next candidate is chosen:
this workflow was recommended as a clean *integration* target, and that is what
it delivered -- the mechanics qualification. It was never established as a
differentiated *performance* workload, and the two were allowed to run together.
Sunk effort is not a reason to continue.

## Recommendation

Do **not** select an idle distribution because it makes the arithmetic
favourable. Network calls, human pauses and code execution are different
application behaviours, not interchangeable benchmark knobs.

This candidate should be judged on whether a real stateful document-analysis
workflow with non-negligible residency opportunity exists. If it does not, close
the candidate rather than search for slower tools. The capacity/weight-streaming
reproduction remains a separate resubmission question and is untouched by this.

Pilot candidates, as explicitly chosen engineering targets and **not** service
requirements, pending held-out validation and explicit truncation reporting:
output cap **96 tokens** (max observed 57, all EOS-terminated), per-visit context
budget **4,096 tokens** (max observed 2,248).

Still owner decisions: the response objective, `delta_min`, `tau_max`, and
whether this application candidate continues.

## Reproduce

```
python .../feasibility/native_task_qualification.py --revision a09a3545... --out native_qualification.json
python .../feasibility/multiturn_session_probe.py  --out multiturn_probe.json
```
