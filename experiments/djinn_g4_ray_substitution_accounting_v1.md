# G4 — comparative accounting protocol for the Ray-actor substitution

> **SUPERSEDED by `experiments/djinn_g4_ray_substitution_accounting_v2.md`**
> (2026-08-17), before any line of Arm R was written. An execution audit found six
> defects that would have let this experiment produce an unfalsifiable or
> asymmetric result: only one of the two named workloads had a measured Djinn
> numerator; "equivalent guarantees" was never enumerated; the shared-infrastructure
> rule was gameable; the familiarity claim in §5 was false because both Djinn
> adapters already existed; §8 conditioned survival on an overhead budget that was
> never frozen; and no overall cross-workload verdict was defined. **Nothing below
> is edited.** The accounting principles it fixes — freezing before the denominator
> exists, equal coverage before any count, `0.5×`/`1.25×` on marginal code, no
> rescue by the OSDI vision — are carried into v2 unchanged. v2 §0 tabulates each
> correction.

Status: **prospectively frozen**, 2026-08-17, **before the baseline exists and
before any comparative number has been produced.** This freezes *how the
comparison will be counted*, not what it will show.

This is the defeater named in
`DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md` §2.4:

> *"If a frozen actor plus an ordinary transactional metadata service and
> `torch.compile` implements this with comparable code and economics, the
> abstraction claim fails."*

Two H-TC1 conditions turn on it — the adapter-code threshold and the abstraction
claim itself — so the counting rules must be fixed now. `DJINN_ADAPTER_COST_RESULTS_V1.md`
already measured the Djinn numerator (41 and 126 SLOC). **Freezing the protocol
after the numerator is known and before the denominator is written is the only
ordering that is honest about what could still be gamed.**

## 1. Research question

For a stateful PyTorch application with consequential non-KV tensor state, does the
Djinn continuation contract require **materially less workload-specific trusted
code** than a competent Ray actor composition **providing equivalent guarantees**,
at acceptable overhead?

## 2. Arms

**Arm D — Djinn.** Registered typed transition over the frozen `v3` continuation
contract, as measured in `DJINN_ADAPTER_COST_RESULTS_V1.md`.

**Arm R — Ray actor + transactional metadata service + `torch.compile` where
applicable.** Must be **competent**, not a straw baseline. It must implement, per
workload:

- alias-preserving capture and restore of the declared state;
- content-derived request identity and retry deduplication;
- version check and compare-and-swap publication;
- actor-generation/epoch fencing so a stale incarnation cannot publish;
- receipts sufficient to decide whether an operation took effect;
- explicit refusal of state it cannot represent.

An arm missing any of these is **not** a valid comparison and must be recorded as
such rather than scored. Kill criterion #11 in reverse: an advantage that comes from
the baseline omitting guarantees is not an advantage.

## 3. What counts as workload-specific trusted code — decided now

**Counted** in both arms:

- the transition/step body as it must be written for that arm;
- capture of native objects into the arm's transport form;
- reconstruction of native objects from that form;
- per-workload schema, type, or bound declarations;
- per-workload failure handling that exists only because execution is remote.

**Not counted** in either arm:

- the native workload itself;
- the experiment harness, oracle, arm selection, seeding, reporting;
- shared infrastructure used unmodified by more than one workload — **amortised,
  not charged**, in both arms symmetrically;
- tests.

**Counted as trusted-but-shared, reported separately, never folded into the
per-workload number:** infrastructure written once and reused. Arm R will have more
of this (a metadata service) and Arm D will have more of it already written (the
contract). **Reporting it separately is the only way the comparison does not become
a proxy for who wrote their shared layer first.**

**Framework-generated or framework-hidden code counts** where it must be
*configured* per workload; the configuration is counted, the generated body is not.

Metric: non-blank, non-comment, non-docstring source lines, by the AST method in
`scripts/djinn_adapter_cost_measure.py`. SLOC is a weak proxy chosen because H-TC1
names it; the engineer-day measure below is the one that reflects difficulty.

## 4. Equal-guarantee requirement

The arms are comparable only at **equal correctness coverage**. Before any code
count is reported, both arms must be run against the **same six-axis oracle** and
the same adversarial set covering: alias topology, RNG (declared-and-refused in
both, per the frozen contract §4.2), retry duplication, concurrent update,
stale-epoch publication, and provenance of state the arm did not produce.

**Any axis where the arms differ is reported as a coverage difference and the code
counts for that workload are reported alongside it, never in place of it.** A
smaller adapter that provides fewer guarantees is not a win.

## 5. Workloads

The two workloads already admitted by the frozen contract: `rnn_word_lm` and
`emformer_online_asr`. **DQN is excluded** — it samples, and §4.2 excludes sampling
transitions from the contract a priori, so it cannot be part of a fair comparison
of *this* contract.

Both arms are implemented by the same person against the same upstream code, with
**Arm R written first** for each workload, so that familiarity with the workload
accrues to the baseline rather than to Djinn.

## 6. Engineering effort

Recorded **contemporaneously**, per workload per arm, in wall-clock minutes with a
one-line log per session. H-TC1's one-engineer-day threshold has been unmeasured
throughout the project because this was not done; not doing it again is a
precondition of this experiment, not a nice-to-have.

## 7. Overhead

Per-boundary latency and bytes moved, both arms, same payloads, paired and
interleaved by the endpoint discipline in `experiments/djinn_transport_endpoint_v5.md`.
Reported as a separate endpoint from the code counts; a code win at 10× the latency
is not a win.

## 8. Decision rule, fixed before the numbers

Let `C_D` and `C_R` be per-workload counted SLOC at equal guarantee coverage.

- **Djinn's abstraction claim survives** on a workload iff `C_D <= 0.5 * C_R`
  (H-TC1's stated threshold) **and** coverage is equal **and** overhead is within
  the frozen budget.
- **The claim is defeated** iff `C_R <= 1.25 * C_D` at equal coverage — the
  baseline reproduces the guarantees with comparable code.
- **Indeterminate** in between, and an indeterminate result is reported as
  indeterminate, not narrated toward either side.

**If defeated:** the broad ABI contribution is declared defeated and is **not**
rescued by appeal to the OSDI vision or to the long-term research agenda.
Individual mechanisms — explicit storage-topology manifests, request-identity
coverage, producer provenance — may remain publishable engineering results, and must
be claimed at that scope.

## 9. What could make this experiment invalid

Recorded now so it cannot be decided later:

1. Arm R missing any §2 guarantee → invalid, not a win for Djinn.
2. Arm D changed in response to Arm R's difficulty → refreeze and redraw.
3. Counting rules reinterpreted after seeing counts → the run is development data.
4. A workload added or dropped after counting begins → recorded with its first
   outcome retained.
5. Shared infrastructure charged asymmetrically → recompute both symmetrically.

## 10. Acceptance

Both workloads, both arms, equal-coverage table, per-workload SLOC with shared
infrastructure reported separately, contemporaneous effort log, paired overhead
endpoint, and the §8 rule applied without amendment.
