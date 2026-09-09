# Natural semantic-observation protocol v1

**Status:** prospectively frozen before any instrumented operator observation,
semantic-on decision or physical counterfactual is collected

**Date:** 2026-08-20

## 1. Question and frozen population

This protocol asks whether one of the three currently unknown PyTorch semantic
classes—storage topology, effects/storage versions, or execution guards—changes a
physical residency/loading action in either operator unit that passed O:

1. Alibaba GenTD26 diffusion serving; or
2. the Roboflow multi-model workflow incident in issue 2448.

No third workload, synthetic fixture or local benchmark may close this protocol.
The public GenTD26 release is a natural production trace, but its published schema
does not contain the PyTorch semantic fields. It may validate explicit telemetry
coverage; it cannot by itself close S.

## 2. Observation unit

One unit is one naturally occurring component decision event—retain, load, evict,
prefetch or refuse—identified before its outcome is read. The event must bind:

- request digest and complete component content, generation, runtime and
  configuration identity;
- alias-deduplicated physical storage bytes and view topology;
- expected and observed effect/storage-version identity;
- expected and observed guard/execution identity;
- before/action/outcome/after timestamps, allocated/reserved/device-total bytes,
  load latency and success/failure; and
- source/run/event provenance verified by an independently provisioned detached
  attestation verifier.

Unknown fields stay Unknown. An operator may positively mark a field irrelevant
only with evidence that the action is invariant to it.

## 3. Equal-access counterfactual

For every sealed event, run exactly one fixed controller twice:

- **explicit arm:** component identity/version, measured unique bytes and load
  latency, active use, queue state, public module structure and any explicit
  annotations available to the operator;
- **semantic arm:** identical inputs and policy plus the sealed storage,
  effect/version and guard evidence.

The request digest and batch/event identity are identical. The explicit arm is not
denied PyTorch metadata available under equal trust. Only the action—not a changed
byte estimate under the same action—constitutes a physical differential.

## 4. Acquisition paths

### A. Public-trace coverage audit

At pinned GenTD26 commit
`0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71`, mechanically inventory field names
and join keys in every released table. Record whether each required observation
field is present, reconstructable, absent or unjoinable. Do not infer PyTorch
storage/effect/guard facts from aggregate GPU memory or component names. The only
valid outcomes are `PUBLIC_TRACE_COMPLETE` or `PUBLIC_TRACE_INSUFFICIENT`.

### B. Operator-instrumented observation

The operator integrates the version-pinned recorder at the actual component
decision boundary and supplies its own verifier. The verifier must authenticate
the detached observation payload; a static token stored beside the trace is
invalid. Djinn researchers receive the sealed record and verifier result, never a
private signing key. Raw tensor values and process pointers are forbidden.

If operator access is unavailable, record `BLOCKED_OPERATOR_ACCESS`. A local replay
or emulation is not substituted.

## 5. Plants before natural outcome

Before reading a semantic-on result, require plants for:

1. changed component content under one display name;
2. changed runtime or configuration under identical weights;
3. aliased views counted as independent allocations;
4. stale effect/storage version;
5. stale guard identity;
6. missing/Unknown semantic evidence;
7. copied attestation on a changed observation;
8. request or policy rebound to an unrelated observation;
9. same physical action with only a changed byte estimate; and
10. a synthetic all-irrelevant record presented as natural.

Every plant must fail at the intended layer. A plant is non-natural evidence and
cannot satisfy the outcome rule.

## 6. Outcomes

- `PASS_S_PHASE`: at least one independently attested natural event in each of the
  two frozen organizations has a semantic-dependent physical action, a measured
  consequence, and a named plant; equal explicit access cannot reproduce it.
- `NARROW_S_ONE_OPERATOR`: the same result in exactly one organization. This may
  authorize only a one-operator mechanism study, not a general R3 claim.
- `DEFER_S_EXPLICIT`: all decision-relevant semantic fields are naturally observed
  and the explicit arm makes every action.
- `INDETERMINATE_S_EVIDENCE`: required semantic fields remain Unknown or natural
  linkage is missing.
- `BLOCKED_OPERATOR_ACCESS`: the public trace is insufficient and neither operator
  supplies an instrumented record.
- `INVALID_S_OBSERVATION`: identity, attestation, temporal, physical or equal-access
  invariants fail.

`BLOCKED_OPERATOR_ACCESS` is an acquisition status, not evidence for or against
Djinn. Only `PASS_S_PHASE` authorizes general R3. `NARROW_S_ONE_OPERATOR` requires a
new scope decision. All other outcomes keep R3--R6 unauthorized.

## 7. Immediate execution order

1. commit this protocol;
2. implement and plant the public-trace coverage reducer without semantic
   inference;
3. run it on the pinned GenTD26 release and seal the result;
4. prepare a minimal operator recorder/verifier handoff using the already tested
   telemetry schema;
5. stop and report the access boundary if no independently attested operator event
   is available.
