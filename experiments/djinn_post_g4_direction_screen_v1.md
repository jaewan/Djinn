# Post-G4 direction screen v1

Date: 2026-08-17. **This is a research-option screen with prospective kill criteria.
It is not a thesis, not a strategy memo, and it adopts nothing.** Nothing here may be
cited as evidence for a claim; every section ends in a screen verdict and a kill
criterion that must be satisfied *before* implementation, not after.

Entry condition: `DJINN_G4_RAY_SUBSTITUTION_RESULTS.md` §0 —
`marginal_code_condition` defeated on both workloads, `overall_G4_confirmatory_verdict`
indeterminate, and the scientific interpretation that there is **no positive support
for continuing to defend the ABI abstraction thesis**.

**Standing prohibition, restated here because this is where it would be violated:**
RNG carriage, parking, copy-on-write, transport optimisation and distributed
placement **may not be invoked to rescue the ABI thesis.** Each is screened below on
its own falsifiable question or not at all.

---

# A. Bounded decoding of untrusted tensor state

## A.1 What G4 actually left standing — one property wide

G4's guarantee matrix row 5 is the only load-bearing row where the baseline could not
reach parity with reasonable effort. The temptation is to read that as "bounded
decoding is Djinn's surviving contribution". **It is not, and the primary sources say
so plainly.** The residual differential is the *intersection* of two properties, and
each property separately is solved prior art:

> **bounded, pre-allocation-validated decoding** ∩ **preserves storage aliasing**

## A.2 Prior art, from primary sources

| mechanism | bounds *before* allocation? | carries storage aliasing? | independently audited? | primary source |
|---|---|---|---|---|
| `torch.load(weights_only=False)` | no | yes (pickle memoisation) | n/a — arbitrary code execution by design | measured in G2 |
| `torch.load(weights_only=True)` | **no** — the only length guard is `strlen > sys.maxsize`, then `read(strlen)`; a caller-supplied length drives the allocation. Read from source; **not a reported vulnerability** | yes — measured exactly, including strides and storage offsets | on *type* safety the allowlist itself was once bypassable to RCE: **CVE-2025-32434, CVSS 9.3, affected `< 2.6.0`, first patched 2.6.0**. Both environments here run torch **2.8.0** and are **not affected** | `torch/_weights_only_unpickler.py` (torch 2.8.0); GHSA-53q9-r3pm-6pq6 |
| **`safetensors`** | **yes** — `MAX_HEADER_SIZE = 100_000_000` checked before the header is parsed; declared header length validated against the buffer; every offset range bounds-checked before access; offsets must cover the buffer exactly; named `HeaderTooLarge` / `HeaderTooSmall` / `InvalidHeaderLength` / `InvalidOffset` / `MetadataIncompleteBuffer` | **no — refused by design**, with documented reasons (lazy-loading incompatibility, on-disk duplication, cross-framework portability) and a documented workaround (`save_model`/`load_model`) | **yes — Trail of Bits, 2023**, commissioned by Hugging Face, EleutherAI and Stability; no RCE found; the polyglot-file gap it did find was fixed | `safetensors/src/tensor.rs`; the audit write-up |
| `torch.distributed.checkpoint`, `torchsnapshot` | partially (structured formats) | **no** — restore *into* caller-allocated objects | no | measured in G2 |
| Djinn continuation bundle | **yes** — eleven limits; `check_manifest_bounds` refuses size and nesting *before* `json.loads` sees the manifest; closed metadata vocabulary; no pickle | **yes** — manifest is authoritative over the storage partition | **no** — 1430 lines, reviewed only inside this project | `djinn/core/continuation_bundle.py`, `djinn/server/registered_transition.py` |

## A.3 The seven questions, answered

**Is pre-allocation validation novel?** **No.** safetensors does it, in Rust, behind
an external audit, as the ecosystem default format. Djinn's eleven limits are a
competent reimplementation of a solved problem in a different serialisation shape.

**Who has the threat model?** Model hubs and anyone ingesting third-party weights,
adapters or checkpoints: Hugging Face, inference providers accepting user-supplied
LoRAs and fine-tunes, federated-learning aggregators, MLaaS fine-tuning services. The
threat model is real and well documented, and the ecosystem's answer to it is
**"use safetensors"** — i.e. an answer that *accepts losing aliasing*.

**What already solves it?** safetensors for the format; `picklescan` and `modelscan`
as scanning defences on legacy pickle artifacts; `weights_only=True` as PyTorch's own
hardening path, which is under active repair (CVE-2025-32434 → 2.6).

**Decoder/library contribution or systems contribution?** **Library.** Every
mechanism at issue lives inside a deserialiser. Nothing about it requires a runtime,
a scheduler, a placement layer or a distributed protocol.

**What motivates it concretely?** CVE-2025-32434 (CVSS 9.3, affected `< 2.6.0`,
**fixed in 2.6.0**) is a real, high-severity instance of the *type-safety* half. It
is cited as evidence that the threat model is real and that PyTorch actively hardens
this surface — **not** as a live exposure: the environments used here run torch 2.8.0
and are not affected. The *resource-safety* half (allocation before validation,
decompression-bomb-shaped inputs) is visible directly in
`_weights_only_unpickler.py`'s `read(strlen)` and has **no published CVE that this
screen could find**. **A resource-exhaustion motivation is currently asserted from
source reading, not from an incident.**

**What baseline and quantitative win would be required?** The strongest baseline is
**not** `torch.load`. It is **safetensors plus an explicit alias-table sidecar** — a
JSON side record of `(tensor → storage id, offset, stride)` layered over
safetensors' bounded reader, reconstructing views after a bounded load. It inherits
the audit for the bounded-read half. **Its size is unmeasured**: no such sidecar has
been implemented here, and any line count for it would be a guess, so none is given.
To beat it, Djinn would have to show
either a property that shim cannot express, or a measured resource-safety failure the
shim admits and Djinn refuses, at comparable throughput.

**Is the contribution large enough for a paper?** **No, on this evidence.** One
format property, layered on an audited existing format, with a threat model whose
owners have already chosen the trade the other way.

## A.4 The circularity that decides it

Untrusted **weights** do not need aliasing — which is exactly why safetensors'
refusal is tolerable to the whole ecosystem. Aliasing is common in **live execution
state** (G4 measured 6 storage groups with 1 shared for the word LM, 126 with 3
shared for Emformer). So the intersection matters only where *live, aliased execution
state crosses a trust boundary*.

**Today that happens in one architecture: a system that migrates continuations
between mutually untrusting tenants — i.e. Djinn's own.** The need for the mechanism
is therefore conditional on the architecture whose value G4 just failed to
demonstrate. A contribution motivated by its own premise is not a contribution.

## A.5 Kill criteria — prospective, all must be survived before any implementation

1. **No third-party need.** If no system outside this project can be identified that
   ingests *aliased* tensor state across a trust boundary, **kill**. Evidence must be
   a named system and its ingestion path, not a hypothetical.
2. **Upstreamable.** If shared-storage support is something the safetensors
   maintainers would accept, or if the alias-table sidecar of §A.3 reaches parity,
   this is a pull request or a small library, **not a paper** — kill as a research
   direction and record it as an engineering task.
3. **No demonstrated resource-safety failure.** If no crafted input can be shown to
   make `torch.load(weights_only=True)` or the sidecar baseline allocate
   disproportionately (measured peak RSS / device bytes) while Djinn refuses at
   bounded cost, **kill**: the motivation is then source-reading, not a failure.
4. **Audit asymmetry unaddressed.** Djinn's decoder is 1430 lines of
   project-maintained code with no external review, against an externally audited
   Rust implementation. Any claim of *better* safety must confront that asymmetry
   with something stronger than a test suite the same project wrote. If it cannot,
   **kill**.
5. **Threat model not adopted by anyone.** If the identified owners have already
   chosen the aliasing-loss trade knowingly, **kill** — the market answered.

## A.6 Screen verdict for direction A — PARKED

> **Bounded alias-preserving decoding is low priority and presently lacks a demonstrated novelty and user-demand case. No implementation is authorized unless the census identifies a real population needing aliased state across an untrusted boundary.**

**The census has since run and answered that question negatively.** Kill criterion K7
of `experiments/djinn_phase1_census_v1.md` fired: **zero of nine** candidates require
aliased tensor state to cross a genuinely untrusted boundary
(`artifacts/asplos/phase1_census_20260817_87ef5de`). The unparking condition is
therefore not met, and this direction stays parked.

It merits at most: (a) the honest one-paragraph statement in the results record of
what row 5 does and does not establish — already written; and (b) optionally, a small
engineering artifact or upstream proposal, not run as research. Criteria 1, 2 and 5
all currently look unsurvivable, and 3 is unproven. **Do not implement.** The census
in `experiments/djinn_phase1_census_v1.md` is the only thing that can unpark it, via
its question C.

---

# B. Negative-result / experience study

## B.1 The question, stated so it can fail

> Under what conditions does a competent Ray actor composition subsume a specialised
> ML-state ABI, and which guarantees remain expensive to compose?

This is answerable, is not a defence of Djinn, and is the only direction where the
existing implementation is an **asset** — a reference implementation and a complete
adversarial harness already exist.

## B.2 What G4 can and cannot anchor

**Can anchor:** the guarantee matrix as an instrument; the common harness and its
seventeen planted defects; a validated pair of arms; the finding that alias fidelity,
complete request identity, provenance, receipts and CAS are each cheap to compose.

**Cannot anchor, and no rewriting fixes it:**

| confound | why it disqualifies generalisation |
|---|---|
| n = 2, not sampled | both workloads were chosen by this project, for this contract, from a set it had already admitted |
| one implementer, high prior familiarity | the same person designed the ABI's adapters and then wrote the baseline knowing both state graphs |
| the baseline's author benefits from its result | the strongest possible conflict of interest in a comparative study |
| single node, single A40 | no distributed, multi-tenant or placement dimension was exercised at all |
| overall verdict indeterminate | the run cannot even confirm its own defeat under its own rule |

## B.3 What would make it publishable — population, selection, minimum scope

**Population.** The class already defined positively in
`DJINN_THESIS_EVALUATION_20260817.md` §0c: long-lived stateful ML applications with
explicit quiescent boundaries, consequential mutable tensor state beyond weights and
KV cache, and requirements for pause/resume, retry, relocation or provenance.

**Selection rule, sealed before implementation.** Draw from a named public corpus —
`pytorch/examples`, `torchaudio`/`torchvision` reference pipelines, a public RL
baseline suite, HF `transformers` examples — stratified by **state shape**, not by
application domain:

| stratum | state shape | example |
|---|---|---|
| S1 | parameter-dominant, mutated in place | word LM training |
| S2 | streaming-cache-dominant, graph-structured, varying storage count | Emformer |
| S3 | replay-buffer / environment-coupled, RNG-consuming | DQN, and note the frozen contract excludes it a priori |
| S4 | optimizer-state-dominant with sharding | any AdamW + FSDP loop |
| S5 | mixed native objects not expressible as a tensor dict | anything with Python-side simulator state |

**Minimum scope for a defensible claim:** ≥8 workloads, ≥4 strata, ≥2 per stratum;
**at least one implementer who did not design either arm**; contemporaneous
effort logging from the first line; the guarantee matrix as a correctness floor with
plants for *every* load-bearing row of *both* arms — the requirement G4 relaxed; and
the selection list sealed and committed before any adapter is written.

**Dependent variables:** marginal trusted SLOC; engineer-hours; guarantee coverage
per row; per-boundary latency and bytes. The first two are the ones that matter and
the ones G4 could not measure honestly.

**What it would produce that G4 cannot:** a taxonomy with a mechanism attached to each
entry — *cheap to compose* (alias fidelity where a single-call serialiser applies;
request identity; provenance; receipts; CAS) versus *expensive to compose*
(bounded pre-parse decoding; identity that binds a process incarnation; atomic
publication when state spans several store objects; anything requiring the framework
to see below the application).

## B.4 Venue

MLSys's call explicitly welcomes work that challenges or reinforces existing
solutions, gives deeper insight into known problems, or rigorously validates
published techniques — the closest structural fit found. USENIX OSDI/ATC advertise no
negative-results or experience track and OSDI asks for highly original ideas at a
~20% acceptance target, so a pure negative result is a poor fit there. A workshop, or
an arXiv report with a fully open artifact, is the fallback and is not a
disappointment for this kind of work.

## B.5 Kill criteria — prospective

1. **No independent implementer.** If ≥1 implementer who did not design either arm
   cannot be secured, the familiarity confound is unfixable and the study is an
   experience report at best. **Do not run the comparative version.**
2. **Corpus cannot be sampled prospectively.** If the workload list cannot be sealed
   before implementation without cherry-picking, **kill** — that is how G4's n = 2
   became uninformative about generality.
3. **No stable taxonomy by the fourth workload.** If the cheap/expensive
   classification does not repeat across the first four, stop and publish nothing:
   the instrument is measuring implementers, not systems.
4. **Scope inflation.** If the study starts needing a cluster, it has become a
   different paper; **stop and re-screen** rather than extend.
5. **Adding a workload to change the answer.** Any workload added after counting
   begins is recorded with its first outcome retained, per G4 v2 §9.4. A workload
   added to obtain a desired result **invalidates the study**.

## B.6 Screen verdict for direction B

**Merits further work, conditionally on kill criterion 1.** With an independent
implementer it is a rigorous, useful and honest contribution and the existing
artifact accelerates it substantially. Without one, the defensible output is an
**experience report** — this project's own record, openly scoped as n = 2 with a
declared conflict of interest — which is worth writing and is not worth calling a
comparative study.

## B.7 Feasibility determination, 2026-08-17

**Whether a genuinely independent second implementer is available cannot be determined from this repository, and it was not inferred.** It is a fact about the project's
people, not about its code, and nothing in the tree bears on it. Kill criterion 1
therefore has no answer yet.

**Classification, pending that answer: a possible EXPERIENCE REPORT with declared
conflicts, not a controlled negative-results study.** The confounds that force this
are unfixable by rewriting: n = 2, one implementer with high prior familiarity with
both arms, and an author of the baseline who benefits from its result.

**The single question that flips the classification:** can the project name an
implementer who designed neither arm? If yes, the frozen design of §B.3 becomes
draftable — at least eight real upstream workloads, at least four structural strata,
independent or counterbalanced implementation, arm blinding where possible, plants for
every load-bearing row in **both** arms, complete marginal/shared/total accounting,
contemporaneous engineering time, disclosed conflicts and familiarity, and a
predetermined interpretation of mixed outcomes. **No such design is drafted here**,
because drafting one would presume an answer this cycle is not entitled to give.

---

# C. OSDI-derived hypotheses — a separate screen

**The OSDI vision may remain a research area. It cannot rescue the ABI thesis**, and
nothing in this section is offered as evidence that it will succeed.

## C.0 The falsifiable question, asserted by no one

> Does framework-derived tensor lifecycle information enable a placement, scheduling
> or multiplexing benefit that a competent Ray plus vLLM/SGLang composition cannot
> obtain with comparable correctness and economics?

**This screen does not claim the answer is yes.** G4 is a direct warning about the
shape of this question: the previous instance of "a dedicated layer does this better"
failed against a baseline assembled in under an hour.

## C.1 The five mechanisms, screened

| mechanism | strongest existing baseline | dependent variable | workload population | correctness condition | prospective kill criterion | old evidence |
|---|---|---|---|---|---|---|
| **lifecycle inference** — deriving state liveness/lifetime from framework-level information | Ray's actor-scoped object store and reference counting, plus 3–5 lines of user-declared lifetime per workload; vLLM's own KV eviction | peak device bytes at fixed p95, or admitted concurrency at fixed SLO | the §B population, stratified | six-axis oracle unchanged across every boundary; no observable state loss | **if user-declared lifetimes (≤5 lines/workload) match inference within the noise band, kill** — inference is then solving a problem a comment solves | OSDI-era numbers are **historical**: different contract, different environment. Not reusable as baselines |
| **immutable/shared vs persistent vs ephemeral classification** | Ray's immutable object store already dedups identical objects; vLLM prefix caching; OS page cache | bytes moved per boundary; dedup ratio across co-resident sessions | co-tenanted sessions over a shared base model | alias partition and values preserved; no cross-tenant leakage | **if Ray object-store dedup plus prefix caching reach ≥80% of the measured dedup, kill** | G2/G3 reusable as *prior-art measurements*, not as baselines |
| **placement hints unavailable below the framework** | Ray placement groups with GPU/NUMA affinity; vLLM's scheduler | p95 latency or goodput under a fixed heterogeneous mix | multi-tenant mix across ≥2 GPUs | identical outputs; no oversubscription failure | **hard resource kill: this project has one A40.** A single-node claim about placement is not testable here, and a 10-line Ray placement-group policy within 10% kills it anyway | none reusable — every prior placement number predates the current contract |
| **long-wait interactive scheduling** | Ray actor with idle timeout plus re-instantiation from a checkpoint; vLLM request preemption | crash-inclusive goodput at fixed SLO; sessions per GPU at fixed p95 | applications whose boundary intervals are long enough to matter | resumed sessions byte-identical on the six-axis oracle | **the parking screen already gates this**: feasibility needs `T_eff >= 2·ΣS_i/(u·B)`. Without a census finding a population inside that region, **do not run** | `DJINN_PARKING_VALUE_SCREEN.md` §9 reusable as the screen itself; the KV park probe is evidence-only |
| **state-aware admission / parking** | admission control on queue depth and token budget (vLLM) plus Ray autoscaling; a state-blind memory high-water mark | goodput and tail latency under overload at a fixed arrival process | overload-driven, same population | no admitted request misses its SLO more often than the baseline | **if a state-blind controller with one high-water mark is within 10%, kill**; and the same traffic inequality applies | same as above |

## C.2 Does any of them deserve a fresh prospective experiment now?

**No — none immediately, and the reason is not pessimism but blocking constraints.**

- Lifecycle inference, classification and admission each face a **cheap incumbent
  baseline** of exactly the kind that just won G4. Their kill criteria are written to
  fire early precisely because that is the failure mode with evidence behind it.
- Placement is **not testable on this hardware.** One A40 cannot support a placement
  claim, and running a single-node proxy would produce a number that does not
  generalise — the mistake G4's n = 2 already illustrates.
- Long-wait scheduling is **gated by arithmetic this project already derived.**
  `T_eff >= 2·ΣS_i/(u·B)` is a necessary condition, and the state-weighted harmonic
  interval makes it stricter than the earlier per-session reading suggested.

**The one cheap prerequisite worth doing** is the census the 2026-08-13 review's
Phase 1 already specified: 8–10 candidate applications, measured boundary intervals
and state volumes, tested against the parking inequality. It costs no new
infrastructure, it is the entry condition for two of the five rows above, and its
outcome is genuinely unknown. It is a **screen**, not a thesis experiment, and if it
finds nothing in the feasible region then the OSDI vision has no economically
feasible entry point on this hardware — which is itself a publishable negative
finding and feeds directly into direction B.

## C.3 What may not be invoked, restated

RNG carriage, parking, copy-on-write, transport optimisation and distributed
placement are **separate questions with separate baselines**. None of them may be
cited as a reason the ABI thesis survives, and none may be started as a way of
continuing to work on it. Each needs its own prospectively frozen protocol or it does
not get run.
