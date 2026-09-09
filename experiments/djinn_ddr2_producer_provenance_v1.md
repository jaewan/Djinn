# DDR-2 — recording which transition produced a continuation

Status: **prospectively frozen**, 2026-08-17, before implementation. Closes
identity-coverage row 4, gap 3, found by G3's second seam.

## 1. The gap

A continuation records `session_id`, `continuation_id`, `version`, its storage
topology, and its metadata. It does **not** record which transition produced it.
G3 showed the consequence: state produced under a transition bound to model M1
executes happily under a transition bound to M2 — **with differing transition
digests** — and nothing notices. The composed baseline had the same hole, so the
seam did not count for Djinn.

## 2. Why the obvious fix is wrong

Refusing whenever the executing transition differs from the producing one would
be simple and would break legitimate use. A session may run **more than one
transition over one continuation**: train and evaluate; a corrected
implementation after a bug fix; a schema migration. Binding a continuation to a
single producer forbids all of that, and this contract has no business deciding
that a caller's second transition is illegitimate.

## 3. Decision: record, expose, and let the caller require

Three parts, and the third is what makes it useful without making it rigid.

**D2-1 — record.** `execute_registered_transition` stamps the producing
transition digest into the continuation it publishes.

**D2-2 — expose.** The value is readable from a restored continuation, so a
caller can see the provenance of state it did not produce.

**D2-3 — let the caller require it.** A request may carry an optional
`expected_producer`. When present it is checked and a mismatch is refused; when
absent, behaviour is exactly as today. **Multi-transition sessions stay legal by
default; callers who need the guarantee ask for it.**

This mirrors `allow_device_flattening`, which is already the contract's shape for
"a stricter thing the caller opts into" — except inverted, because the safe
default there is refusal and here it is permission. That inversion is deliberate
and is the reason D2-3 exists rather than a blanket refusal.

## 4. What this is not

**Not a claim that provenance is now enforced.** It is recorded and checkable. A
caller that never sets `expected_producer` gets no more safety than today — it
gets *visibility*, which it did not have.

**Not a fix for the composed baseline's version of the seam.** G3's finding
stands: composing a content hash with a checkpoint leaves the pairing unchecked.
This changes what Djinn can offer, not what composition does.

## 5. Constraints

- **Schema bump required.** The continuation gains a field, so
  `CONTINUATION_SCHEMA` goes v2 → v3 and `tests/test_continuation_api_frozen.py`
  updates in the same commit, per the frozen API procedure.
- **A continuation with no recorded producer stays valid** — seeded continuations
  have no producing transition, and old bundles must not become unloadable.
  The field is optional and its absence means "unknown", never "invalid".
- The digest is recorded, not the implementation: no code, no closure, no
  pickling.

## 6. Falsifiers, all required

1. A continuation produced by a transition carries that transition's digest.
2. A **seeded** continuation carries no producer and validates.
3. `expected_producer` matching the recorded value is admitted.
4. `expected_producer` **mismatching** is refused.
5. `expected_producer` **absent** is admitted regardless — multi-transition
   sessions stay legal.
6. `expected_producer` present against a continuation with **no** recorded
   producer is **refused**, because a caller that asked for the guarantee must not
   silently get nothing.
7. The G3 S2 scenario — state from an M1-bound transition, executed under an
   M2-bound one — is **refused when the caller asks** and **admitted when it does
   not**, which is the whole design in one test.

## 7. Acceptance

All seven falsifiers; both suites; F10 six axes; the v3 gate summary digest
byte-identical at `9fdf5e36…`; Section 9 probe 4/4. The strict-xfail recording
the gap must be **updated in this commit**, since closing it makes the suite fail
otherwise — which is exactly what that mechanism is for.
