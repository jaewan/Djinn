# ASPLOS submission program — reaching OSDI scope with a defensible core

Date: 2026-08-21. Status: **PROGRAM PLAN. NOT A RESULT. NOT AN AUTHORIZATION.**

This document orders the work required to submit an ASPLOS paper of comparable
standing to the accepted OSDI'26 submission. It does not freeze any experiment.
Each phase below requires its own prospectively frozen protocol before
implementation, per the standing methodology in `DJINN_DESIGN_AND_RESEARCH_PLAN.md`
R1–R7.

It supersedes nothing. It reorders priorities in light of facts recorded
between 2026-08-17 and 2026-08-21. **2026-08-21 kill (authoritative for this
file):**

- AdaBN writable-set density: falsified by EI-all-buffers (`ALL_BUFFERS_TIE`).
- General effects opportunity in the frozen torchvision frame: failed
  (`KILL_EFFECTS_NOVELTY`). Precise statement: compiler-derived writable sets
  did not produce a material opportunity in that frame — not a theorem about
  every future PyTorch application.
- Automatic compiler effects: not an ASPLOS contribution.
- Tensor Process: retained as architecture.
- AdaBN: retained only as a mutation/isolation fixture.
- Shared frozen weights: systems fact, not certificate value.
- `requires_grad`-only partitioning: unsafe control.

No effect scheduler, effects headline, second catalog, or two-host campaign
justified by effects. Salvage inventory:
`experiments/asplos_osdi_salvage_inventory_v1.md` →
`NO_DEFENSIBLE_ASPLOS_CORE`. No ASPLOS manuscript from this program until a
new frozen core exists (none is identified).

Historical context that led here:

1. every axis of "transactional Tensor Process beats an equal-information
   Ray/PyTorch composition" is measured and negative or tied;
2. the classification-soundness work the OSDI reviewers actually demanded is
   implemented and is currently labelled "not a paper contribution"; and
3. multi-session sharing with in-place mutation was then untested (G4 never
   covered it). It was subsequently tested (AdaBN + all-buffers + census) and
   did not yield a submission core.

## 0. What the paper claims, and what it does not

**Claim (withdrawn as submission thesis, 2026-08-21).** The candidate below was
the program's falsifiable core. EI-all-buffers and the torchvision census
falsified the capacity/novelty half. It is retained only as a historical
statement of what was tested:

> For programs that mutate persistent buffers in place, PyTorch's own export
> metadata does not identify the writable set; automatic derivation from the
> decomposed graph does; and that derivation is a prerequisite for physically
> sharing one model across concurrent sessions. Without it, a competent
> implementer must either clone per session or change program semantics, and a
> plausible hand-written policy silently corrupts tenants.

**Not claimed.** Lower latency than an equal-information service. Exclusivity
versus a service that consumes the same certificate. Less workload-specific
integration code. Automatic lifecycle. Arbitrary PyTorch. Density.

The chain that must hold end to end:

```text
sound automatic writable-set derivation
  -> provably safe physical sharing of a mutable-in-place trunk
  -> a capacity or admitted-session-count advantage over the safe alternatives
  -> confirmed over a physical client/worker network
```

The third arrow is the one that has never bound. It is the go/no-go.

## 1. Why this and not the previous framing

Reviewer #429D asked that caching gains not be presented as semantic
scheduling gains, and named Clockwork/AlpaServe or an LRU ablation as the
missing baseline. R5 escalated that into a substitute holding the same
PyTorch/export information, judged on SLO-goodput. For an *automatic
derivation* claim that bar is close to unfalsifiable, and R5 concedes it in the
same paragraph: "Djinn is not required to possess information that Ray cannot
access."

Reviewers #429A and #429D both asked for a correctness and completeness
argument for the lifecycle classification rules. #429D specifically attacked
Rule 2's refcount proxy. That argument now exists and is stronger than
requested: strict export reports `buffers_to_mutate={}` while train-mode
BatchNorm writes those buffers, and `run_decompositions({})` enumerates them.
That is the reviewer-requested contribution, and it is the only mechanism in
the tree with no matched substitute that was built independently of it.

Reviewer #429C's objection stands and must be answered head-on: the taxonomy
is ELF, and the contribution is not the taxonomy. The answer is that the
contribution is the *soundness argument plus its consequence*, not the three
segment names.

## 2. Phase R0 — venue eligibility (parallel, external, blocking)

Owner: user. Not blocked by any experiment. Can invalidate the entire program,
so it starts now and is not deferred behind science.

Required artifact: either the official OSDI'26 withdrawal, rescission or
invalidation record, **or** a written ASPLOS program-chair determination that
resubmission of this work is permitted.

The repository currently proves acceptance (3 Accept, 1 Weak Reject), shepherd
assignment and entry into camera-ready in `OSDI_Paper/reviews.txt`. It does not
contain the later administrative disposition. Until one of the two artifacts
above exists and is filed in the repository, **no manuscript may be submitted**
regardless of scientific outcome.

**R0 status, 2026-08-21 (user-attested).** The user stated that OSDI'26 paper
#429 was already retracted for an administrative reason, and authorized this
program to proceed. That attestation unblocks scientific work. It is **not**
the official artifact required above. File the retraction/rescission record or
chair determination in this repository before any manuscript is submitted. Do
not treat this paragraph as that filing.

## 3. Phase A — close the three gaps the audit found

These are prerequisites, not contributions. Each is small. All three will be
found by a reviewer if left open, and the second one determines which
applications Phase B can even use.

### A1. Live enforcement is admission-time only

`_ReadOnlyStorageBarrier` refuses schema-declared writes; the production
post-step check compares `tensor._version` on R representatives. Measured
2026-08-21 on CPU and A40: a train-mode BatchNorm forward changes
`running_mean` and leaves `_version` at 1. Both mechanisms are blind to the
exact write the paper is about. Registration still byte-compares R, so an
incomplete certificate cannot deploy; but after `detach_authoritative_images()`
nothing re-proves R immutability, and CUDA-graph replay never re-enters the
barrier.

Options, in preference order:

1. Digest or byte-compare R group representatives at publication. Correct, and
   the cost is measurable and reportable as overhead.
2. Sample R verification on a frozen schedule (every k-th publication), with
   the schedule declared in the paper.
3. Disclose precisely: enforcement is admission-time plus schema-visible-write
   interception, and continuous R immutability is not proven at steady state.

Do not present option 3 as enforcement. If cost forces it, the paper says so.

### A2. Coverage hole: buffer-free and eval-mode programs are refused

The constructor requires a `BUFFER_MUTATION` witness:

```text
decomposed graph exposes no buffer mutation; raw export is not authority
```

Verified 2026-08-21: `TinyFrozenBackbone().eval()` and a Linear-only module are
both refused. The admitted class is therefore *train-mode modules with at least
one mutating buffer*. Transformers using LayerNorm or RMSNorm have no running
statistics and are excluded, which is exactly the model family needed to make
capacity bind.

Required change: admit an empty mutation set, with the certificate explicitly
recording `mutation_witness=absent` and `D = trainable closure only`. This
widens coverage without weakening anything — when the mutation set is genuinely
empty, `requires_grad` closure *is* the correct writable set, and the
certificate should say so rather than refuse.

Consequence the paper must state plainly: the safety residue exists only where
hidden buffer mutation exists. For LayerNorm-only transformers there is no
residue, and a hand-written policy is correct. That bounds the claim's domain
honestly and pre-empts an obvious reviewer attack.

### A3. Cross-incarnation fencing does not exist

G4's independent Ray-plus-SQLite/WAL arm reached guarantee parity and exceeded
Djinn on cross-incarnation fencing. `ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md`
states outright that sessions do not survive a CUDA worker restart. This is a
guarantee *deficit* against the substitute, in a paper whose subject is
guarantees.

Either implement worker-restart survival for committed Data over the existing
`PersistentStateStore`, or place the deficit in limitations in the reviewer's
first two pages. Do not omit it.

**A3 decision, 2026-08-21:** limitations fork. See
`experiments/asplos_tensor_process_a3_restart_limitations_v1.md`. Do not
implement process-crossing rehydrate in this cycle.

## 4. Phase B — a model and application where sharing binds

This is the phase that decides the paper.

### B1. Why the current programs cannot carry it

At N=768 on ResNet-18: shared Text 129 MiB across 60 storage tokens; unshared
clones 32.1 GiB across 46,080. The slope is right, but 32.1 GiB fits in a
46 GiB A40, so the frozen decision was `SLOPE_HOLDS_UNSHARED_DID_NOT_BIND`.
Tiny and ResNet-18 are mechanism programs. No capacity claim can rest on them.

Binding requires `N · R > 40 GiB` at an `N` the harness can actually drive:

| trunk | approx params | approx R (fp32) | N to reach 40 GiB |
|---|---:|---:|---:|
| ResNet-18 (current) | 11.7 M | 45 MB | ~900 |
| ResNet-50 | 25.6 M | 102 MB | ~400 |
| EfficientNet-B7 | 66 M | 264 MB | ~150 |
| Wide ResNet-101-2 | 126 M | 504 MB | ~80 |

A trunk in the 250 MB–1 GB range binds at N in the tens to low hundreds, which
is far more tractable to orchestrate than N=768 and leaves headroom for private
Data.

### B2. Frozen selection rule — write this before screening

Freeze these criteria in a protocol, commit, then screen. Do not adjust them
after seeing a candidate's numbers.

1. Real application with a natural shared-trunk / per-session-mutable-state
   structure. Not a fixture, not contrived for the mechanism.
2. Pinned weights and revision; deterministic construction.
3. Contains at least one mutating buffer inside the certified program.
   A candidate that does not is not disqualified — it is a *coverage* datum
   under A2 and belongs in the coverage matrix.
4. `R` large enough that the clone arm binds a 40 GiB budget at a runnable `N`.
5. Two selected candidates must be structurally different in *effect class*,
   not merely in architecture family.

### B3. Candidate effect classes, in order of claim strength

Each requires a feasibility probe before commitment: does the mutation appear
in `run_decompositions({})` as `BUFFER_MUTATION`, and does the program admit?

1. **Normalization statistics.** BatchNorm running mean/variance/count.
   Already proven to produce the residue on Tiny and ResNet-18. Large CNN
   trunks (ResNet-50, EfficientNet, Wide ResNet) bind. Application: per-tenant
   head training or probing over one shared frozen trunk in train mode, which
   is a real personalization pattern.
2. **Quantization observers.** `torch.ao.quantization` observers accumulate
   `min_val` / `max_val` in buffers on every forward and are not parameters.
   A different effect class from normalization, a real deployment pattern
   (QAT / calibration), and `requires_grad` is unambiguously wrong for it.
3. **EMA or momentum-encoder state.** Where the update is inside the traced
   forward, the mutable buffer is *model-sized*, so misclassification is both a
   correctness failure and maximally consequential for the sharing decision.
   Highest claim strength, highest feasibility risk — most implementations
   update EMA in the training loop rather than in `forward`, which puts it
   outside the traced program. Probe before relying on it.

Do not select a second model family merely for breadth. R7 wants a different
*mechanism-exercising structure*.

### B4. The capacity campaign

Arms, all with the same trunk, same private per-session state, same batch:

| arm | writable set | sharing | expected |
|---|---|---|---|
| Djinn | certificate | shared Text | safe, shared |
| EI-cert | certificate, thin controller | shared Text | tie — report as certificate portability, not defeat |
| EI-trainable | `requires_grad` only | shared Text | **unsafe**; cross-session corruption |
| Clone-per-session | any | none | safe, pays `N · R` |

Endpoints, frozen before running: maximum admitted `N` at zero correctness
failures; HBM at fixed `N`; unique storage tokens; and for the unsafe arm, the
magnitude and detectability of the corruption.

The argument the campaign must support: the safe options are *Djinn/EI-cert*
(needs the derivation) or *clone* (pays the memory). EI-trainable is the
cheap-looking third option and it is wrong. Therefore the derivation is what
licenses the shared curve.

Pre-empt reviewer #429D explicitly: this is **not** cache versus no-cache.
EI-cert is the cache-equivalent arm and it ties. The differentiator is that the
independent hand-written policy is incorrect, and the paper must *show* the
corruption on the selected application, not assert it.

### B5. Stop rules — freeze these

- `DEFER_NO_BIND` — the clone arm does not bind at any runnable `N`.
- `DEFER_POLICY_SAFE` — on the selected application a competent hand-written
  policy is correct (for example because the trunk would naturally be run in
  `eval()`), so the residue is an artifact of forcing train mode.
- `DEFER_NOT_CONSEQUENTIAL` — the corruption exists but changes no application
  outcome the paper can name.
- `STOP_INVARIANT_WEAKENED` — any arm passes only by relaxing CAS, the barrier,
  identity, or replay.

`DEFER_POLICY_SAFE` is the most likely failure and the most important to face.
If the honest engineering answer to the selected application is "call `eval()`
on the trunk," the claim has no application and the program stops here.

## 5. Phase C — second effect class (R7 breadth)

Repeat B4's correctness and capacity structure on the second selected effect
class. Requires explicit authorization before a second application enters the
tree, per the standing constraint.

A single-effect-class result narrows the claim to that class; it does not by
itself defer the paper, but it must be stated as a single-domain result.

## 6. Phase D — multi-host confirmation

Last, deliberately. Two hosts do not create an advantage: wires were already
matched on loopback (ResNet 819 KB Djinn versus 808 KB EI TCP), and a real link
adds comparable latency to both arms. What two hosts provide is external
validity for a claim that already exists, plus the GPU-free client story in a
real deployment (measured 6.748× environment size ratio, C1a).

One relative effect is real and should be reported, not headlined: on loopback
the fixed control-plane tax dominates the ratio, and over a physical link that
tax becomes a smaller fraction of end-to-end time. That reduces a penalty; it
is not a win.

Required per R6: separate physical client and GPU worker hosts; mechanism
on/off, semantic-versus-profile metadata, shared-versus-unshared, and
local-versus-remote ablations; trials or traces as statistical units, not
pooled requests.

Running Phase D before Phase B would deliver a physically-remote confirmation
of a tie.

## 7. Paper assembly — what is withdrawn and what is disclosed

### Withdrawn outright

- "80 concurrent agents versus 48 OOM." Reviewer #429D correctly observed that
  no experiment supported it; our own measurement refuted it (both arms cap near
  16–24; the real effect was graceful degradation under overload).
- Weight-streaming and resident-fraction performance. The sealed ring audit
  bound zero parameters and installed zero placeholders.
- InferCept comparison. The policy simulation is not an InferCept result.
- A100 density and GPU-hour or economic claims.
- 21× client footprint, already replaced by the measured 6.748×.

### Disclosed in limitations, in the first two pages where load-bearing

- Integration burden goes against Djinn: G4 measured 1.6× and 2.75× more
  workload-specific trusted SLOC than a Ray-plus-WAL composition; H-LT1
  reproduced the direction (0.85× and 0.78×) on PyTorch tutorial programs.
  Four workloads, two externally chosen.
- Latency: Djinn loses to transport-matched EI TCP on the happy path, and both
  lose to a CUDA-graph TCP arm. The residual is the control plane, not kernels.
- Admitted class: declared subset, one `nn.Module`, registered loss and
  optimizer, plain tensors. Universal interception is not claimed; the OSDI
  transparency claim at that generality is withdrawn.
- Guarantee deficit: no cross-incarnation fencing unless A3 is implemented.
- Enforcement scope per A1.
- Every campaign labelled `LOCAL_LOOPBACK` until Phase D exists.

### Answering the reviews directly

Reserve a subsection for #429A/#429D on classification correctness — this is now
the paper's core, and the `buffers_to_mutate={}` finding is the evidence. Answer
#429C's ELF objection by conceding the taxonomy and locating the contribution in
soundness plus consequence. Answer #429B's batching and concurrency question or
declare single-client explicitly; do not leave it ambiguous a second time.

## 8. Ordering, and why

| order | phase | why here |
|---|---|---|
| parallel from now | R0 venue | external, can invalidate everything, not science-blocked |
| 1 | A2 coverage | determines which applications Phase B may use |
| 2 | A1 enforcement, A3 fencing | the campaign's honesty depends on them |
| 3 | B2 selection rule frozen and committed | methodology requires freezing before screening |
| 4 | B3 feasibility probes | cheap; prevents committing to an untraceable effect |
| 5 | B4 capacity campaign | go/no-go for the paper |
| 6 | C second effect class | R7 breadth, only if B4 passes |
| 7 | D multi-host | confirmatory external validity |
| 8 | paper assembly | after the number exists |

## 9. Do not work on

- Another localhost latency pass against EI-cert or EI TCP.
- More unshared-Text N-clone sweeps on small models.
- Reviving density, KV parking, or the hero framing.
- A second server, coordinator, framing family, or storage authority.
- LazyTensor generality claims.
- Socket tuning.
- Withholding replay, durability, or the certificate from a baseline to
  manufacture a gap. An advantage that exists only because one arm omits a
  guarantee the other provides is not an advantage.

## 10. Honest assessment of achievable strength

On problem framing and mechanism rigor this program is stronger than the
accepted OSDI submission: a checkable certificate replaces three heuristic
rules, and the unsoundness it repairs is demonstrated rather than argued.

On breadth of headline numbers it will be narrower. OSDI's multiples were
measured against baselines reviewer #429D explicitly objected to. Held to
cache-equivalent baselines, those multiples shrink or vanish, and this project
has now watched that happen on admission policy, trace semantics, latency, and
integration burden.

What is reachable is one sound core plus one capacity chain that survives a
cache-equivalent baseline, with the negatives disclosed. Whether that reads as
ASPLOS-strong depends almost entirely on Phase B: whether the application is
real and whether `N · R` binds. If Phase B returns `DEFER_POLICY_SAFE`, the
correct output is a compiler-soundness paper at a smaller venue, or no paper,
and the artifact stands on its own.
