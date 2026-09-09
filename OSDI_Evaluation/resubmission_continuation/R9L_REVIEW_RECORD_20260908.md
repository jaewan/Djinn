# R9-L independent review record

Three existing agents were assigned bounded runtime, measurement and application
reviews. These are source reviews and probes, not an expert vote or acceptance
prediction. Runtime/application reviewers stayed read-only. The measurement
reviewer subsequently implemented its requested reducer repairs in two owned
files; its final reducer is therefore also reviewed by the main agent.

## Runtime

The reviewer independently exercised a shuffled complete twelve-head tiny map:
observed attention batches 4/8/12, cold-reference agreement, unchanged defaults,
original tensors, zero borrows and removed hooks after a later allocation refusal,
and successful retry. Additional custom-position probes at lengths 1/4/7 had
maximum score error 1.19e-7. These are CPU observations, not public GPU results.
The main agent's preserved CPU suites independently cover these obligations.

Accepted correction before GPU acquisition: the NNsight growing helper initially
reordered full vocabulary logits before selecting scores. Select scores first
in both arms; actual NN CPU tests were rerun afterward. This avoids attributing
an unnecessary vocabulary-sized copy to baseline overhead.

Known cost difference retained transparently: Djinn copies borrowed originals
into working tensors, whereas NN reads retained prefixes/donors where possible.
Both may retain originals on GPU. This is measured implementation work, not an
inherent cost of a lifecycle abstraction or a reason to hobble the baseline.

## Measurement

Accepted corrections: require clean/corrupt margin resolution as well as patch
effects, observe actual inner-attention rows, require the exact twenty distinct
block/arm/schedule cells, bind source/protocol/inputs to public qualification,
and preserve a genuinely selective restoration control on fixed confirmation
when growing legitimately restores every prefix. Preserve fixed exact outputs;
the new variable-batch path has its separately stated 0.05-nat margin gate.
Application timing includes captures, selection, confirmation, responses and
close. NN retains legal per-case bundling. Client-only warmup is not a comparable
cold setup endpoint because NN loads before ready whereas Djinn registers lazily.

## Application and thesis

Growing scheduling would strengthen the demonstration of useful checkpoint-fed
execution if it survives a complete task-qualified public comparison. If both
systems improve similarly, it is a common algorithm benefit, not exclusive
capability or cross-system superiority. Another scheduler consumes existing
custody responsibilities; it is not a new state family or common physical KV
backing. Small immediate-use states do not demonstrate pressure or parking value.

The reviewer supplied a concrete necessity counterexample to investigate only
after this packet: carry clean and unmodified recipient rows inside the growing
batch and fork recipient rows per layer, patching from the current clean row.
For equal geometry, 14/26/.../146 rows total 960 block-row evaluations, matching
12 clean capture + 12 recipient capture + 936 growing replay. This is unimplemented
and may differ numerically or in cost; it prevents claiming persistent deep
checkpoints are necessary or that this schedule is globally optimal. It does not
refute a measured improvement over the fixed schedule.
