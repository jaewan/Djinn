# Multi-model dormancy — design (the configuration vLLM cannot follow)

Companion to [DESIGN.md](DESIGN.md), which tests `N` sessions on **one** model.
This tests `N` sessions across **`M` models whose weights do not fit together**,
with session state surviving model turnover.

Written now so the choice between the two does not cost a week of deliberation.
Run this if the M=1 pilot ties arm B'; run it after M=1 if that pilot separates.

---

## 1. Why this configuration and not the other

At M=1 Djinn competes with vLLM on vLLM's home ground. A tie is a plausible and
honest outcome, and §2 of DESIGN.md concedes that the mechanism argument does
not survive against an external KV tier.

At M>1 with `sum(weights) > VRAM` there is **no vLLM configuration that follows**:

- one engine serves one model for the engine's lifetime;
- `M` engines require `M x weights`, which by construction does not fit;
- serving `M` models therefore means tearing an engine down and standing another
  up, and **every session's KV dies with the engine** — no connector rescues
  state whose engine no longer exists.

That is a capability gap, not a percentage. Capability gaps survive review.

**The claim:** for `N` sessions distributed over `M` models with
`sum(weights) > VRAM` and think time `T`, Djinn sustains sessions whose state
survives model turnover, at an `N` no alternative reaches without either
recomputing every resumed prefix or losing the session.

**Falsified if** a vLLM configuration reaches the same `N` with the same state
guarantee, or if Djinn's turnover cost per switch exceeds the recompute it
avoids.

## 2. What must be true, checked before running

E1 already measured Djinn's model switching honestly, and it is **not** free:
registration and retirement of the three-model roster cost real seconds. This
design only works if turnover is amortised across sessions:

- one turnover serves all sessions currently on that model, so its cost divides
  by the number of sessions resumed per residency window;
- session KV is 1.07 GB against 14.48 GB of weights, so parking `k` sessions
  costs far less than one model swap;
- with the tree digest, registration of a 14.48 GB model is ~3 s rather than
  ~30 s, which is what makes repeated turnover affordable at all.

**Pre-run arithmetic, to be checked not assumed:** at `M=3` on a 48.3 GB A40
only one 14.48 GB model is comfortably resident beside `N x 1.07 GB` of KV. A
switch costs one registration plus one retirement. If that exceeds
`k x prefill`, batching sessions by model is mandatory and the scheduler, not
the mechanism, becomes the subject — say so rather than discovering it.

## 3. Arms

**A. Process per session per model.** The status quo taken to its conclusion.
Fails immediately; record the exact failure.

**B. vLLM, one engine, model switching by teardown.** The only way stock vLLM
serves `M` models on one GPU. Sessions on the outgoing model lose their KV and
must reprefill on return. This is the honest incumbent and it is **not** a straw
man: it is what a deployment actually does today.

**B'. vLLM with an external KV tier, switching by teardown.** The connector
preserves prefixes across engine teardown if it is an external store. **Check
this specifically** — if LMCache survives an engine restart, B' keeps its state
and the capability gap narrows to turnover cost rather than state loss. That
finding would be as important as the experiment.

**B''. `M` concurrent vLLM engines, if and only if they fit.** At `M=2` with a
small second model this may be feasible and must then be included. Record the
largest `M` for which it fits; beyond that the arm is infeasible by arithmetic,
which is itself the result.

**C. Djinn.** One server, `M` models registered content-addressed, ring
residency with turnover, sessions parking on `IO_WAIT`. `C'` with inferred
dormancy as in DESIGN.md §4.

## 4. Workload

`M = 3` models of comparable size (the frozen E1 roster: llama7b 13.48 GB,
mistral7b 14.48 GB, phi2 5.56 GB — `sum = 33.52 GB`, which exceeds what fits
beside `N` sessions of KV).

`N` sessions assigned round-robin to models. Each session: `K = 5` turns of an
8192-token prompt, `G = 32` generated tokens, think time `T` between turns.
Session-to-model assignment is **fixed** so turnover is driven by the arrival
pattern rather than by a scheduler choosing conveniently.

Sweep `T ∈ {10, 60, 600}` — the M=1 design's rationale applies, with the wall
clock caveat in its §8. Add a **switch-rate** dimension: sessions clustered by
model (few switches) versus interleaved (many switches). The interleaved case is
where turnover cost bites and where this design is most likely to fail honestly.

## 5. Metrics

**Primary — `N_max(arm, T, pattern)`** as in DESIGN.md, plus a metric that arm B
cannot satisfy at all:

**`state_survival`: the fraction of resumed turns that reused persisted state
rather than recomputing it.** Djinn should report ~1.0; arm B ~0.0 by
construction; B' is the open question. Report it per arm as a first-class result
— it is the state guarantee made numeric.

**Secondary:** turnovers per completed turn; GPU bytes by category (weights,
resident KV, parked KV) sampled through the run; p99 turn latency split by
whether the turn required a model switch; per-arm failure mode at `N_max + 1`.

## 6. Where this fails honestly

- **Turnover cost dominates.** If switching costs more than the prefills it
  saves, Djinn loses and the answer is a batching scheduler, not this mechanism.
  Report it; do not add a scheduler mid-experiment and re-run.
- **B' survives teardown.** Then the gap is turnover efficiency, not capability,
  and the claim must be restated as such.
- **The ring stall.** Model turnover goes through ring retirement, which
  currently carries an unexplained 25-60 s epilogue stall specific to one model
  (see the setup-attribution results). **This experiment cannot produce a clean
  number until that is fixed** — it would charge a random half-minute to every
  switch. This is a hard prerequisite, unlike for the M=1 design, whose parking
  path does not touch ring retirement.
