# Djinn — improvement plan

Date: 2026-08-17. Supersedes no protocol; every phase below still needs its own
frozen protocol before it runs.

> **REVISION 2026-08-17, after Phase A completed and F14 ran.** Three changes,
> and one of them is a hole this plan never had.
>
> **R1 — Phase C is effectively decided; stop treating it as open.** F10/F11/F13
> (three workloads executing under byte-identical six-axis oracles) plus F14
> (three silent failure modes turned into refusals or correct results) make
> **C3 — correctness and isolation** the thesis. The remaining work is defending
> it, not choosing it. C1 stays screened-dead, C2 stays hardware-blocked.
>
> **R2 — NEW Phase G, prior art, and it gates everything.** This plan never
> mentioned it and the paper skeleton concedes "citations require a separate
> primary-source pass". For a C3 thesis that is the first thing a reviewer
> attacks. See §10.
>
> **R3 — NEW Phase H, scale.** Every result is toy-sized: the largest
> continuation in the project is 53.44 MiB and four of six are under 5 MiB.
> Nothing has been shown at a size where any of this is load-bearing. See §11.
>
> Also folded in: **redo F14's D1 on tied embeddings**, where alias loss causes
> behavioural drift rather than ~2 KB of duplication (see the correction in
> `DJINN_F14_CORRECTNESS_DIFFERENTIAL_RESULTS.md`); and **raise Phase B's
> priority**, because the positive claims now rest on six hand-picked workloads
> and three hand-picked failure modes.

## 0. The situation this plan has to answer to

| | status |
|---|---|
| StateProgram contract | **0/6 admitted** — solid negative, blocker is expressiveness |
| RTT contract | **2 of 6 tested admitted** — Emformer (inference), word LM (training) |
| Memory-reclamation value | **dead for Emformer**, measured, ~1400× gap |
| Screen across six workloads | only `rnn_word_lm` opens, needing an unjustified deployment |
| Transport | ~27 ms, ~30× above hardware floor, layering defect identified |
| Endpoint | v5 implemented; 5 generations, **2 authorized verdicts ever** |
| Correctness machinery | strong — six-axis oracles, identity coverage, planted-defect tests |

The pattern in that table is the thing to fix. **This project builds mechanism
faster than it validates the problem the mechanism serves.** Six transport
experiments ran against a value premise that took ten minutes to refute. Every
phase below therefore has an explicit gate that can end or redirect it, and the
cheap decisive measurement always precedes the expensive build.

## 1. Principles adopted from what went wrong

**P1 — Screen before build.** No engineering on a workload until
`DJINN_PARKING_VALUE_SCREEN.md` is applied to it. Two numbers, ten minutes.

**P2 — A stop rule must gate the activity being performed.** The kill experiment
gated *proceeding to Ray*; nothing ever gated *further transport work*, so six
experiments ran under a rule that could not stop them. Every protocol must name
what it stops, and that must be the thing being done.

**P3 — Architecture before micro-optimisation.** The path is 30× above its floor
for structural reasons. Python-level work on top of a structural defect is
motion, not progress.

**P4 — Lessons go into checks, not memos.** The alias-severing `.clone()` was
found in the DQN adapter, written up in a memo, and then reproduced by me in F11.
A memo does not execute. Every recurring defect class becomes a test or a lint.

**P5 — No extrapolation beyond the measured range is stated as a quantity.** Two
extrapolations were refuted by measurement this session, both a short window read
as a trend.

## 2. Phase A — complete the expressiveness picture (cheap, do first)

**Why.** The strongest asset is the negative result, and it is currently stated
against two different contracts with two different denominators: 0/6 under
StateProgram, "2 of 6 *tested*" under RTT. "2 of 6 tested" is a weak number. A
complete RTT admission count is a much stronger claim in either direction.

**Do.** Build RTT adapters for the four untested workloads — `dqn_cartpole`,
`botorch_closed_loop`, `sd15_ddim`, `pyg_tgn` — and run each against the same
six-axis oracle as F10/F11. The adapters exist natively; this is porting, not
research.

**Expect trouble, and record it rather than fixing it away.** `dqn_cartpole`
draws from Python's `random`, which the contract *declares and refuses*;
`pyg_tgn` could not be run deterministically at all; `sd15_ddim` never passed its
native oracle. Each refusal is a data point about contract expressiveness and is
worth as much as an admission.

**Gate.** None — this is cheap and informative under every outcome.

**Output.** A complete table: for each of six workloads, admitted or refused
under StateProgram and under RTT, with the mechanism of refusal named.

## 3. Phase B — workload-selection validity

**Why.** Six hand-picked workloads are not a sample. The negative result cannot
be published as a general claim without showing the selection did not produce it.

**Do.** Freeze a selection rule **before** looking at candidates: source
population, inclusion criteria, exclusion criteria, and sample size. Then draw a
fresh holdout and run it through the v3 oracle protocol unchanged.

**The rule must separate the two claims**, because they need different samples:

- *expressiveness* — diversity of state structure is what matters;
- *value* — the screen is what matters, and a sample chosen for diversity says
  nothing about value.

Conflating those is precisely the error that put Emformer at the centre of this
project.

**Gate.** If the holdout's admission rate differs materially from the development
set, the development result was selection-driven and must be restated.

## 4. Phase C — decide the thesis

Gated on A and B. Three candidate propositions, and the project has never chosen
between them explicitly:

**C1 — memory reclamation.** Currently the implicit thesis. Screened dead for
five of six workloads; `rnn_word_lm` opens only under a per-tenant training
deployment at low duty cycle that nobody has justified. *To pursue: justify that
deployment as realistic with external evidence, then measure it.*

**C2 — placement and migration.** Moving sessions between GPUs for balancing or
maintenance. A different value proposition that the screen does not model and
this project has never tested. *Blocked: one GPU on this host.* Needs hardware,
and needs its own criterion — the screen does not apply.

**C3 — correctness and isolation.** Transactional state with versioning,
content-addressed identity, alias-preserving restore, fail-closed validation, and
exactly-once receipts. **This is what the implementation demonstrably delivers**,
it is evidenced by F10/F11 six-axis byte-identical oracles and by the four defect
classes identity coverage caught — and it has never been claimed as the
contribution.

**My recommendation is to take C3 seriously as the primary thesis** and treat C1
as a screened-and-mostly-negative secondary result. The performance story is dead
for everything measured; the correctness story is demonstrated and unclaimed.
That is an unusual position to be in and it is being wasted.

**Gate.** Phase D and E do not start until C is answered.

## 5. Phase D — architecture, in this order

Only if a performance thesis survives Phase C. Order matters and is the reverse
of what this project did.

1. **Parameterize the integrity model by trust domain.** Hash at boundaries that
   cross trust, not on every local join. Deletes four PCIe crossings and two host
   copies per boundary. This is a *design* change with a security argument
   attached, not an optimisation — it needs its own DDR and its own falsifiers,
   because it narrows when the digest binds anything.
2. **Async park on the store's existing copy stream**, overlapped with compute.
   Changes the metric from latency to occupancy. Requires the endpoint to measure
   occupancy, which v5 does not.
3. **Binary manifest** — fixed-size records for the storage and view tables,
   replacing canonical JSON on the hot path.
4. **Python-level work last**, if at all.

**Gate before starting:** a workload that passes the screen *and* a justified
deployment. Absent that, D is filed, not scheduled.

## 6. Phase E — implementation hygiene (do regardless, cheap)

Independent of the thesis, and small:

- **Bound pinned memory globally**, not per-thread. Currently N threads × 4
  buckets × ~5 MiB, never released to the OS.
- **Reconcile the digest pool with PyTorch's intra-op threads** to avoid
  oversubscription on a loaded host.
- **Make the alias-severing `.clone()` a check, not a memo** (P4). A test that
  builds a module with shared-storage parameters, round-trips it through a
  registered transition, and asserts the storage partition survives. Two
  independent occurrences justify a permanent check.
- **Audit for other aspirational code.** The DPDK stub advertised "~100 Gbps
  (zero-copy)" over a `.so` that never existed. It has been made honest; nothing
  has verified there are no others.
- **Document the Python floor.** State the per-storage cost model in the DDR so
  that future work does not rediscover it as a surprise.

## 7. Phase F — the instrument

Endpoint v5 is implemented and unqualified. **Do not qualify it speculatively.**
It matters only if Phase C selects a performance thesis, and if D2 lands the
right metric becomes occupancy rather than paired latency — which would need a
v6 anyway.

One thing *is* worth doing now, because it is cheap and it invalidates prior
numbers: **re-check whether the autograd leak explains the endpoint's residual
bias.** Every one of the five generations ran with memory growing ~6.6 MiB per
boundary through each run. That is a plausible cause of the drift v4's rejection
rule was built to catch and of the −0.1 ms slot bias that five hypotheses failed
to explain.

## 8. What to stop

- **Transport optimisation: closed.** Not paused. Reopening requires a workload
  through the screen and a justified deployment, and then Phase D order applies.
- **No further endpoint generations** until there is something to measure.
- **No new mechanism** — RNG carriage, durable recovery, external effects,
  capabilities — until Phase C names the thesis. The DDR deliberately excluded
  these; that exclusion should hold.

## 9. Sequencing

```
A (complete RTT picture)  ──┐
                            ├──► C (decide thesis) ──► D (architecture, gated)
B (holdout validity)      ──┘                     └──► write-up
E (hygiene) — anytime, independent
F (instrument) — only the autograd re-check now
```

A and B are independent and both cheap relative to what has already been spent. C
is a judgement that needs their output. D is gated behind a justified deployment
and should stay filed until then.

The single most valuable thing in this plan is **C3** — recognising that the
demonstrated contribution is correctness rather than performance, and that the
evidence for it already exists and is sitting unused.


## 10. Phase G — prior art, and it gates the thesis (NEW)

**Why it is first.** C3 claims correct transactional state migration. The
immediate reviewer question is *"how does this differ from the systems built to
do that, and do they have these failure modes?"* F14's baseline is `torch.save`,
which is the **idiom**, not the state of the art. Nothing in this repository
engages TorchSnapshot, `torch.distributed.checkpoint`, or Orbax, and the existing
competitor table has `%TODO` citations that the review brief already flagged.

**The structural point, which is the real finding.** Djinn's three differentials
live in **three different domains**, each with its own incumbents:

| differential | domain | incumbents |
|---|---|---|
| D1 alias/topology fidelity | serialization | `torch.save`, **DCP**, TorchSnapshot, safetensors |
| D2 content-addressed identity | artefact registry | HF hub, MLflow, content-addressed stores |
| D3 exactly-once under retry | distributed execution | Ray, Temporal, workflow engines |

**No single incumbent covers all three.** So the honest claim is a
**conjunction**, and the review brief already asked whether the conjunction is
honest given the conceded partials. A conjunction claim is weak *unless the
conjunction is shown to be necessary* — that is, unless composing the three
incumbents leaves a gap.

**That is the experiment worth running, and it is sharper than F14.** Build the
composed baseline — DCP for state, a content hash for identity, an idempotency
key for retry — and look for a failure **at the seams**. The plausible one: a
workflow engine's idempotency key does not know about the checkpoint's content
identity, so a retry issued after the underlying state changed replays a receipt
that no longer corresponds to the state it was computed from. Djinn's request
digest covers state versions and content together, so it cannot.

**Do, in order:**

1. Re-run F14's three differentials against **DCP** and **safetensors**, both of
   which are already available here. Record honestly which failure modes those
   systems already prevent. *If DCP prevents D1b, that differential collapses and
   the claim shrinks — which is the point of running it.*
2. Do the primary-source pass on TorchSnapshot, Orbax, CRIU/`cuda-checkpoint`,
   and Ray's object store. Not installed here; a reading pass, with every cell in
   the competitor table sourced or removed.
3. Only then attempt the composed-baseline seam experiment.

**Gate.** If the incumbents individually prevent all three, C3 has no
contribution and the project should say so.

## 11. Phase H — scale (NEW)

Largest continuation in the project: **53.44 MiB** (`rnn_word_lm`); four of six
are under 5 MiB and one is 560 bytes. Real checkpointing systems target GB–TB.

Every correctness claim currently rests on structures of a few hundred KB, and
several costs this project measured — per-storage Python overhead, JSON manifest,
hashing — scale with structure size and count in ways that are not obviously
benign. **At minimum, one result must be established at a size where the claim is
load-bearing.** The word LM at 53 MiB is the only candidate in hand; anything
larger needs a new workload.

This is not a performance phase. It is a validity phase: a correctness property
demonstrated only at toy scale is a correctness property demonstrated only at toy
scale.

## 12. Revised sequencing

```
G1 (test vs DCP/safetensors)  ──► G2 (primary sources) ──► G3 (composed seam)
                                        │
B (holdout validity) ───────────────────┼──► defend C3 ──► write-up
H (scale) ──────────────────────────────┘
F14-D1 redo (tied embeddings) — small, do alongside G1
E (hygiene) — largely done
D (architecture) — still filed, still gated
```

**G1 is the next action.** It is hours of work, it uses systems already installed,
and it either sharpens the C3 claim or kills it. That is the same shape as the
capacity measurement that should have preceded six transport experiments.
