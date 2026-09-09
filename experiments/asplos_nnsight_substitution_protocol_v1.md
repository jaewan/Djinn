# Prospective NNsight/NDIF direct substitution protocol v1

Status: **FROZEN** 2026-08-18, before any Djinn-specific adaptation was written
and before any comparative outcome was computed.

## 0. Why this experiment exists, and whose finding it is

`DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md` §4.4 and
§5.2 established, five days before the application screen, that NNsight/NDIF is
the strongest direct baseline for activation intervention and that activation
"cannot be the headline novelty absent a direct comparison". This protocol
executes the comparison that review specified. It is not a new finding; it is the
discharge of an outstanding obligation, and the earlier record is authoritative
wherever it is more specific.

The application screen
(`experiments/asplos_application_selection_protocol_v1.md`, frozen
`d8595ee5c916c0f15a904cc46ffb14a53f7b2d16088caa69393e5adf6948a9ef`) selected the
activation-intervention workflow as primary. This protocol is that selection's
**direct defeater test**. It runs before operator-closure tracing and before any
Ray performance work.

## 1. Characterization of the incumbent, from current primary sources

Recorded before the comparison so the comparison cannot be shaped by it.

- NNsight executes user-authored interventions on model internals, locally or on
  **NDIF's shared remote infrastructure**, selected by `remote=True`
  (Fiotto-Kaufman et al., ICLR 2025, arXiv:2407.14561; `ndif-team/nnsight`).
- Interventions are written inside `with model.trace(...)`. Execution is
  deferred: the block is compiled into an **intervention graph**, serialized, and
  executed where the model is already resident.
- Values do not survive the trace unless `.save()` is called on them.
- `model.session()` groups **multiple traces into one request**, and a value saved
  in one trace may be used by another trace **within that session**.
- **NNsight 0.6 (2026-02-26) serializes functions and classes by value**, sending
  local packages to the server and rebuilding them there, so user-defined helper
  code does run remotely. Fixed setup cost fell from ~1,100 µs to ~210 µs, with
  2.4–3.9x end-to-end speedups over 0.5.15.

The 0.6 change matters: **we may not assume Djinn wins on programmability.**
"Runs custom user code remotely" is no longer a Djinn-only property.

## 2. The hypothesis under test

> **H-NN1.** For the selected activation-intervention workflow, Djinn preserves
> arbitrary PyTorch-style intervention state across *independently submitted,
> human-separated* interactions, under explicit ownership and resource control,
> without forcing activation egress to the client and without bundling the whole
> experiment into one intervention graph — and NNsight/NDIF does not.

The differential being tested is **cross-request worker-side persistence**, not
remote access to internals, which the incumbent already owns.

Falsifier: if NNsight expresses the same eight tasks with equal or less
workload-specific code and comparable persistence and isolation, H-NN1 fails.

## 3. Matched conditions

Identical across arms, fixed before implementation:

- model `distilgpt2` @ `2290a62682d06624634c1f46a6ad5be0f47f38aa`, and
  `openai-community/gpt2-xl` @ `15ea56dee5df4983c59b2538573817e1667135e2`;
- the same clean and corrupted prompts, the same module path, the same patch
  position, the same seeds;
- the same numerical oracle: captured-activation equality and top-k logit
  agreement against the native reference in
  `artifacts/asplos/native_activation_intervention_20260818`;
- **the same A40**, self-hosted on both arms. Public NDIF runs on unmatched
  hardware and its latency may not be read as an abstraction comparison; this is
  the review's §5.2 instruction and it is binding.
- the same torch build (`2.8.0+cu128`) in both arms' environments;
- environments are isolated: `.venv-a40-nnsight-20260818` for the incumbent. No
  sealed Djinn environment is mutated, because their `pip-freeze` is provenance
  for sealed artifacts.

## 4. Required tasks

Each arm must express all eight. A task an arm cannot express is recorded as
`UNSUPPORTED` with the reason, not scored as zero code.

- **T1** capture an activation and selectively return it;
- **T2** patch an activation within one trace/run;
- **T3** reuse an activation across two traces within one remote session;
- **T4** pause between **independent** requests and reuse the activation
  afterward;
- **T5** user-authored tensor arithmetic and reductions on a captured activation;
- **T6** execute a locally defined helper or module remotely;
- **T7** two concurrent isolated users;
- **T8** cancellation, failure, ownership, cleanup, and stale-handle behaviour.

T4 is the hypothesis-bearing task. T3 and T6 are the tasks where the incumbent is
expected to be strong.

## 5. Required measurements

1. correctness against the frozen oracle;
2. application-specific code changes;
3. trusted client and server code;
4. deployment and setup changes;
5. client dependency footprint (installed unique bytes and dependency closure);
6. activation traffic and total network traffic;
7. whether state remains **worker-resident** across human-separated requests;
8. latency and concurrency, **same A40 only**;
9. isolation, retry, failure, quota, and cleanup semantics;
10. supported model and intervention breadth;
11. every deviation from this protocol, including those unfavourable to Djinn.

## 6. Code-counting rules, frozen before implementation

- The counting rule is **imported unchanged** from
  `scripts/djinn_adapter_cost_measure.py`, the same AST rule G4 used. It is not
  re-derived for this experiment, and it is not tuned after seeing counts.
- **Counted:** code that exists only because the workflow runs through that arm's
  remote boundary — trace blocks, `.save()` calls, proxy handling, handle
  management, session plumbing, serialization glue, ownership and cleanup calls.
- **Not counted:** the interpretability logic itself (prompt construction,
  choosing a layer, the arithmetic being performed), which is identical across
  arms by construction; import lines; blank lines; comments.
- Counted spans for both arms are **frozen and sealed before either arm's numbers
  are read**, exactly as G4 froze Arm D's spans before Arm R existed.
- Per-arm declarations are reported both included and excluded, as G4 did, since
  that choice changed nothing there and its neutrality must be shown here too.

## 7. Guarantee-equivalence rules, frozen before implementation

A code comparison is only meaningful between arms providing the same guarantees.
Before counting, each arm is scored on a guarantee matrix, and any row where the
arms differ is recorded **in both directions**:

ownership of captured state · isolation between concurrent users · behaviour on
client death · behaviour on worker restart · stale-handle rejection · explicit
cleanup · retry identity · quota or admission control · activation egress
required or not · breadth of expressible intervention.

An advantage that exists only because one arm omits a guarantee the other
provides is **not an advantage** (kill criterion #11). Coverage inequality on any
load-bearing row forces an `indeterminate` verdict for the overall comparison,
exactly as it did in G4 — the marginal-code subcondition may still be reported
separately and validly.

## 8. Decision rule, frozen

Adopted verbatim from the user's direction and consistent with the 2026-08-13
review §5.2:

- If NNsight expresses the workflow with **equal or less** code and comparable
  persistence and isolation → **demote activation intervention to a compatibility
  example**; it is not the paper's value application.
- If Djinn's only advantage is **syntactic resemblance to ordinary PyTorch** →
  that is judged insufficient to carry ASPLOS.
- If Djinn **uniquely preserves worker-side intervention state across real human
  idle**, materially reduces movement or recomputation, and retains strong
  isolation and cleanup → the primary application survives.
- If private state remains **too small to create a meaningful system effect** →
  use the diffusion fallback, or narrow/defer the paper. Note the Phase 4
  measurement already bounds this: a full 48-site gpt2-xl cache is 0.63% of
  weights at 128 tokens and 5.05% at 1024.
- **Do not start the `__torch_dispatch__` redesign until this defeater is
  resolved.**

## 9. Anti-gaming conditions

- Neither arm's implementation may be revised after its counts are read.
- The Djinn arm may not add a mechanism invented to win a specific task.
- Reinterpreting any rule in §6–§8 after seeing counts makes the run development
  data rather than a result, by `djinn_g4_ray_substitution_accounting_v2.md` §9.3.
- Failures, `UNSUPPORTED` tasks, and protocol deviations are reported whether or
  not they favour Djinn.
