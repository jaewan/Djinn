# R2 semantic differential protocol v1.1

Status: **prospectively frozen after auditing v1's result; before corrected coding
or corrected verdict**

Date: 2026-08-20

V1 is preserved. Its `DEFER_S_EXPLICIT` result is withdrawn from confirmatory use
because the reducer allowed `decision_relevant=false` to bypass the frozen rule
that missing natural linkage is `unknown`, never negative. The coder used that path
for storage topology, effects/versions and execution validity even though the
sources did not expose those fields. Source silence does not prove irrelevance.

All v1 units, field classes, baselines, causal criteria and outcome rules remain
unchanged. V1.1 adds one rule:

- `decision_relevant=false` is valid only with `irrelevance_evidence=true` and a
  nonempty source-grounded explanation showing the physical action is invariant to
  that field. If a field could change unique resident bytes, artifact validity or
  safe reuse but the natural source does not expose it, code relevance or linkage
  as `null`; the outcome is `INDETERMINATE_S_EVIDENCE` unless another rule decides
  the gate.

The corrected reducer must reject an ungrounded false relevance value. Plants must
show both a supported-irrelevance path and the formerly accepted bypass. No source,
unit, baseline or threshold may change.

Consequences remain unchanged: only `PASS_S_PHASE` authorizes R3. An indeterminate
result blocks implementation and identifies the missing evidence; it is not
reinterpreted as a negative semantic result.
