# DDR-1: the narrowest high-value continuation-contract extension

Status: **proposed**, not implemented. Written for Phase 2 of
`DJINN_STRONG_SCIENCE_NEXT_SESSION_20260815.md`.

Date: 2026-08-15. Evidence base: `DJINN_STRONG_SCIENCE_LEDGER_20260815.md`
(§3–§4) and `DJINN_SIX_NATURAL_WORKLOADS_RESULTS_V2.md`, artifact
`artifacts/asplos/six_natural_gate_v2_20260815_5ca5de7`.

Labels: **O** observed, **D** derived, **I** interpretation, **H** hypothesis,
**F** falsifier.

## 1. Decision summary

Adopt a two-part extension, and nothing more:

1. **Continuation Bundle** — a typed, non-pickle state model that makes the
   unique-storage graph, the alias/view reconstruction rules, and a structured
   non-tensor metadata schema explicit.
2. **Registered Typed Transition (RTT)** — a content-addressed, versioned,
   server-registered transition invoked by digest, executed *inside the existing*
   borrow → compute → compare-and-publish pipeline.

Deliberately **not** in scope: RNG carriage (declare-and-refuse instead, per D4),
arbitrary Python process capture, exactly-once external effects, durable
recovery, authenticated capabilities.

First target: **`emformer_online_asr`**. Correctness testbed: `rnn_word_lm`.
See §5, which reverses the intuitive ordering for a reason grounded in the
protocol's own selection criterion.

## 2. What the evidence actually says (O)

O1. Four of six workloads pass a complete native pause/serialize/restore oracle;
**zero** are admitted by the current contract. The blocker is contract
expressiveness, not pause fidelity and not transfer throughput.

O2. The current admission unit is a flat `aten::` DAG with six structural
constraints (ledger §3): no control flow (C1), `state_outputs ⊆ state_inputs` so
no new state may be allocated (C2), tensor-only outputs (C3), detached outputs so
no autograd graph survives (C4), no RNG (C5), no alias/layout identity (C6).

O3. The operation *vocabulary* is not the constraint —
`execute_bounded_program` dispatches through a universal ATen dispatcher. The
constraints are structural.

O4. Alias topology is real and load-bearing in **`rnn_word_lm` only**: it holds
all eight LSTM parameters in one storage (cuDNN flat weights) and their eight
gradients in another.

O4a. **Correction, found while resolving R1 in this DDR.** The sealed artifact
reports one shared storage group for `emformer_online_asr`. That group is
spurious. Measured directly: of 80 streaming-state tensors across 61 storages,
the single "shared" group is 20 **zero-sized** tensors, every one of which
reports `data_ptr() == 0` and `storage.nbytes() == 0`. Empty tensors all carry a
null data pointer, so grouping by pointer invents sharing that does not exist.
`emformer_online_asr` has **no genuine intra-continuation aliasing**.

The adapter's `alias_signature` has been corrected to exclude zero-byte storages
and to report `zero_sized_tensor_count` separately. The sealed artifact is
retained unmodified; its oracle verdicts are unaffected, because both arms
produced the identical spurious grouping and therefore the identical digest — the
defect inflated a reported metric, it never caused a false pass or a false fail.

O5. Mutable state is a small fraction of resident state where it matters:
`emformer_online_asr` needs 298.01 MiB resident but mutates only 5.28 MiB
(1.8%). `rnn_word_lm` mutates 53.42 of 53.42 MiB.

O6. **RNG consumption, measured per transition** (this is new since the sealed
artifact and corrects an earlier overstatement of mine):

| Workload | Generators advanced across one transition |
|---|---|
| `rnn_word_lm` | **none** — frozen config sets `dropout=0.0` |
| `emformer_online_asr` | **none** — beam search is top-k, not sampled |
| `dqn_cartpole` | Python `random` only |
| `botorch_closed_loop` | `torch` CPU only |

O7. The store already implements, with real threaded hostile-schedule tests,
guarantees 1 (single owner/version), 2 (no lost update, replay-safe receipts),
3 (read isolation), 6 (fencing/leases), and 8 (bounded cleanup). Guarantees 4
and 5 are unimplemented; guarantee 7 is sound only where no state aliases.

## 3. Problem statement

Admit at least one natural workload whose *entire* required continuation is
expressible, without weakening any guarantee the store currently provides, and
without omitting optimizer state, decoder hypotheses, environment state, caches,
schedulers, RNG, or small metadata.

## 4. Two aliasing relationships that must not be conflated (D)

D1. Djinn deliberately guarantees **caller isolation**: a resident state must not
alias the caller's tensor, so later local mutation cannot reach remote state.
This is pinned by `test_asplos_m0_state_store.py::
test_resident_state_does_not_alias_the_callers_tensor` and stated in
`RUNTIME_INTERFACE.md`.

D2. The workloads require **intra-continuation aliasing**: two states *within one
continuation* share a storage, and that partition is part of the state's meaning.

These are different relationships. The extension must add D2 while preserving
D1. Concretely: ingestion still copies out of caller memory (D1 holds), and the
copy reconstructs the bundle's internal storage partition (D2 holds). Any design
that satisfies D2 by handing back caller memory is rejected.

## 5. Target selection, including a finding that reverses the obvious order

The v1 diagnostic nominated the word LM and Emformer. The v2 census retests that
and confirms both on state grounds (O4, O5). But the two are *not* equally
valuable, and the reason is in the protocol's own selection logic.

I1. Protocol v1 excluded `cifar10_training` because "its frozen tutorial is an
ordinary uninterrupted training loop and supplies no application-native wait for
external input." **`rnn_word_lm`'s boundary — after each BPTT chunk and
optimizer step — has exactly the same property.** It is a continuous training
loop with no external input to wait for. By the selection criterion the study
itself applied, the word LM is a weak *value* target even though it is an
excellent *state* target.

I2. `emformer_online_asr`'s boundary is "after each decoded audio chunk," which
is genuinely input-driven: a streaming ASR session waits for the next chunk of
audio. That is the idle Djinn exists to exploit, and it coincides with the best
mutable-to-resident ratio measured (1.8%, O5).

Decision: **Emformer is the first admission target.** The word LM is retained as
the correctness testbed — its state is dense, its aliasing is the sharpest
measured case (O4), and its training semantics stress in-place mutation — but a
performance claim must not rest on it.

H1. If Emformer is admitted, parking only mutable state moves ~5.28 MiB against
~298 MiB resident. Whether that beats a competent matched actor is **unknown**
and unauthorized to measure until admission exists.

## 6. Alternatives considered

### Alternative A — extend the flat ATen DAG

Relax C2, add RNG and alias descriptors, and express backward plus the optimizer
step by tracing them into explicit `aten::` operations on the client (torch.fx /
AOTAutograd), keeping the server a pure declarative interpreter.

- **For:** preserves the strongest security posture — the server never executes
  caller-supplied code, only a validated bounded DAG. Reuses every existing
  validator, digest, and receipt path. No new trust boundary.
- **Against, decisive:** data-dependent control flow is *not expressible at all*.
  RNN-T beam search prunes a variable-length hypothesis list per frame, so
  Emformer — the first target and the one with the real application wait — cannot
  be admitted under A at any effort. A traced training step also produces
  thousands of operations against a 4096 limit and rebinds to PyTorch internals
  that change across releases.
- **Verdict:** rejected as the primary mechanism. It remains the right shape for
  workloads that genuinely are straight-line tensor math, and nothing here
  removes it.

### Alternative B — Registered Typed Transition + Continuation Bundle (**chosen**)

The server holds a registry of *registered*, content-addressed, versioned
transition implementations with declared typed signatures. A request carries a
transition digest, a state-handle set with expected versions, typed inputs, and
a declared generator-consumption set. Execution happens between the existing
`borrow_many_for_execution` and `compare_and_swap_many` calls.

- **For:** admits arbitrary control flow *inside a registered, identified unit*,
  so both beam search and a training step work. The ownership, versioning,
  snapshot-consistency, fencing, and cleanup machinery is untouched, so
  guarantees 1, 2, 3, 6, 8 are preserved by construction rather than by re-proof.
- **Against:** it crosses the "server executes no caller code" line that A
  defends. This is the real cost and must not be understated.
- **Mitigation:** registration is explicit, content-addressed, and versioned —
  the same identity discipline already applied to model weights, where a
  fingerprint hit with differing content is *refused* rather than aliased
  (`ce4967e`). A transition digest binds to exactly one implementation; a second
  registration of one digest with different bytes is refused. Transitions run
  under the caller's session ownership, lease, and epoch fencing, and are
  declared side-effect-free (§8.9).
- **Verdict:** chosen, in the narrowest form of §7.

### Alternative C — no contract change; client drives the transition

Keep state server-resident; the client reads state, computes locally, and
publishes via the existing CAS write.

- **For:** zero contract change; every guarantee trivially preserved.
- **Against, decisive:** for Emformer the client would need the 298 MiB model it
  does not have, and the 5.28 MiB of state would cross the wire twice per audio
  chunk. This *is* the semantics-matched network actor that protocol v2 §12 names
  as the comparison baseline. Adopting it as the design would concede the
  question.
- **Verdict:** rejected as a design; retained as the baseline to beat.

### Non-goal — arbitrary Python process capture

Explicitly excluded by the takeover prompt and not revisited here.

## 7. The narrowest sufficient scope

Scope is cut to what O1–O6 show is *necessary*, and no further:

| Element | In scope now | Why |
|---|---|---|
| unique-storage graph + alias/view reconstruction | **yes** | O4: the word LM aliases genuinely; guarantee 4 unmet. Note O4a: the *first target* does not exercise it |
| typed structured metadata (variable-length int lists, scalars, nested records) | **yes** | Emformer's hypothesis is non-tensor structured state |
| new-state allocation (relax C2) | **yes** | a continuation grows its token list and rotates caches |
| control flow inside a registered transition | **yes** | O2/C1; beam search is data-dependent |
| RNG **carriage** | **no** | O6: neither target consumes RNG |
| RNG **declaration + fail-closed refusal** | **yes** | a transition that declares consumption must be refused, never silently run |
| exactly-once external effects | no | prompt non-goal; both targets are effect-free |
| durable recovery, authenticated capabilities | no | prompt non-goals |

D3. Excluding RNG carriage is justified by measurement, not convenience. It is
also the difference between a small extension and a large one: RNG restoration
across CUDA devices is environment-scoped and would import a determinism
contract the targets do not need.

D4. **Declare-and-refuse is the honest form of that exclusion.** The contract
gains a `generators_consumed` field. If it is non-empty, admission is refused
with `unsupported_contract: rng_not_carried`. This makes the gap explicit and
machine-checked rather than a silent assumption — which is exactly the failure
mode protocol v2 §9.1 was written to prevent. `dqn_cartpole` and
`botorch_closed_loop` will be refused on this ground, correctly.

## 8. Design elements

### 8.1 Immutable registered model identity
Unchanged. Model weights remain content-addressed Text Segment entries. A
continuation references a model by fingerprint; the 298 MiB of Emformer weights
are Text, never continuation state. This is why the movable state is 5.28 MiB.

### 8.2 Complete mutable tensor-storage graph
```
storages: [ { storage_id, nbytes, device_class } ]          # unique, counted once
tensors:  [ { tensor_id, storage_id, dtype, shape,
              stride, storage_offset, name } ]
```
Every tensor names its storage. The storage partition *is* the alias graph. A
restore allocates each storage once and rebuilds every tensor with `as_strided`.

### 8.3 Scalar and structured metadata schema
A closed, versioned type system: `int`, `float`, `bool`, `str`, `bytes`,
`list<T>` (variable length), `record{...}`, and `tensor_ref(tensor_id)`. Encoded
canonically. **No pickle** — the v2 harness used `torch.save` for its oracle,
which is acceptable for a local research oracle and unacceptable for a server
contract. Anything outside the type system is `Unknown` and fails closed.

This is sized by Emformer's beam: `list<record{tokens: list<int>, predictor_out:
tensor_ref, state: list<list<tensor_ref>>, score: float}>`.

### 8.4 CPU and CUDA RNG state
Not carried (§7, D3/D4). The bundle carries `generators_consumed: [..]`, and a
non-empty set is refused. Reserved for a later DDR.

### 8.5 Alias/view reconstruction rules
Restoration is defined, not incidental: allocate each `storage_id` once at
`nbytes`; materialise each tensor as `as_strided(shape, stride, storage_offset)`
over its storage. Zero-byte storages are represented explicitly rather than by a
null pointer, so empty tensors never collapse into one another (O4a). Two tensors with one `storage_id` are guaranteed to alias after
restore. Ingestion copies out of caller memory first (D1), then reconstructs the
partition (D2).

### 8.6 Transition identifier and versioned schema
`transition_digest` (content hash of the registered implementation) plus
`schema_version`. The registry refuses a digest rebound to different bytes, and
refuses an unregistered digest. Input/output schemas are declared and validated
before execution.

### 8.7 Ownership and lease authority
Unchanged. Bundles are owned by the creating session, carry the session id on
every operation, renew the same worker-side lease, and are destroyed by the same
cleanup path.

### 8.8 Base version and atomic compare-and-publish
Unchanged. A transition declares `expected_versions`, computes from one
version-consistent snapshot via `borrow_many_for_execution`, and publishes
through `compare_and_swap_many` under the existing publication guard, with the
existing `(session, transition_id)` replay receipt.

### 8.9 Side-effect policy and idempotency boundary
A registered transition is declared side-effect-free with respect to the world
outside its bundle. Simulator state that lives *inside* the bundle is internal
mutation, not an external effect — v2 showed CartPole's environment is fully
serializable, so this is a real category, not a loophole. The idempotency
boundary is the transition: resubmitting the same `(session, transition_id,
digest)` replays the receipt without recomputing.

### 8.10 Fail-closed behaviour
Refusal, before any state changes, on: unregistered or rebound transition digest;
schema version mismatch; a metadata value outside the type system; a non-empty
`unknown` component set; a non-empty `generators_consumed`; an unsupported dtype;
a storage/tensor graph that is not internally consistent (dangling `storage_id`,
or a tensor whose extent exceeds its storage).

## 9. Guarantee preservation

| # | Guarantee | How it is preserved |
|---|---|---|
| 1 | one authoritative owner/version | unchanged `compare_and_swap_many` |
| 2 | no lost update / stale async publication | unchanged CAS + replay receipts |
| 3 | read isolation from unpublished mutation | unchanged staging-before-publication |
| 4 | dtype, shape, stride, offset, alias topology | **newly met** by §8.2/§8.5 |
| 5 | deterministic RNG restoration | **explicitly out of scope**, enforced by refusal (§8.4) |
| 6 | worker/session/lease fencing | unchanged |
| 7 | complete, non-double-counted accounting | **newly correct** — charge unique storages once (§8.2), which is what O4 makes non-trivial |
| 8 | bounded cleanup on failure | unchanged drain/release paths |
| 9 | rejection of unknown/unsupported state | **strengthened** by §8.3/§8.10 |

D5. Five of nine guarantees are preserved *by not touching their
implementation*. That is the principal argument for B's narrowness: the risk is
concentrated in the state model and the registry, not in the concurrency core.

## 10. Invariants

- **INV-1** At most one version is published per `(session, transition_id)`;
  resubmission returns the identical receipt.
- **INV-2** A transition computes from exactly one version-consistent snapshot.
- **INV-3** `restore(serialize(B)) == B` for the storage partition and for every
  `(dtype, shape, stride, storage_offset)`.
- **INV-4** No bundle storage aliases any caller-supplied tensor.
- **INV-5** Charged bytes equal the sum over unique storages, each counted once.
- **INV-6** A transition digest binds to exactly one implementation.
- **INV-7** Any refusal in §8.10 leaves every version and every byte unchanged.
- **INV-8** A transition declaring generator consumption never executes.

## 11. Falsifiers — to be written before implementation

- **F1 (INV-3)** Bundle two tensors sharing one storage; restore; assert equal
  `data_ptr` and that an in-place write through one is visible through the other.
- **F2 (INV-3, from O4)** Bundle an `nn.LSTM(200,200,2)` after
  `flatten_parameters()`; restore; assert unique storage count is **1**, not 8.
  This is the exact case ledger O8 measured failing today.
- **F3 (INV-5)** Charged bytes equal the sum over unique storages, counted once.
  **Corrected during step 1:** the original wording claimed F2's bundle would
  otherwise be charged 8×. That is wrong. The eight LSTM parameters *tile* their
  flat buffer without overlapping, so a value-only copy yields eight storages
  whose bytes sum to the same total — tiling loses storage count and object
  identity, not bytes. Byte inflation requires *overlapping* views, so F3 is now
  discharged by two tests: a tiling case (charged once, carried once, one
  storage preserved) and an overlapping case where a value-only copy genuinely
  triples the bytes and the bundle still charges once.
- **F4 (INV-4)** After ingest, mutate the caller's tensor; assert bundle state is
  unchanged. Guards against satisfying F1 by aliasing caller memory.
- **F5 (INV-1)** Two writers from one base version: exactly one wins; the loser
  changes nothing.
- **F6 (INV-6)** Register digest D with implementation X, then D with Y → refused.
- **F7 (INV-8)** Submit a transition declaring `generators_consumed=["torch_cpu"]`
  → refused with `rng_not_carried`, no state change.
- **F8 (INV-7)** Submit a bundle with a dangling `storage_id`, an out-of-extent
  tensor, and separately a pickled metadata value → each refused before staging.
- **F9 (INV-7)** Kill the worker between staging and publication → versions
  unchanged, no partial publication.
- **F10 (end-to-end)** Run Emformer's ten boundaries through the RTT path and
  compare against the v2 native arm on outputs, final state, metadata, and alias
  signature — the same §6 comparison the native oracle already passes.

D6. F10 is the admission test. Until it passes, `emformer_online_asr` stays
`unsupported_contract` and no comparative measurement is authorized.

## 12. Compatibility

The wire boundary is frozen (`RUNTIME_INTERFACE.md`); this requires a negotiated
successor, not a silent mutation. Proposed: `WIRE_PROTOCOL_VERSION = 3` adding
`REGISTER_TRANSITION = 0x1E` and `EXECUTE_TRANSITION = 0x1F`.

O8. **The interface ledger is stale relative to the code.**
`RUNTIME_INTERFACE.md` documents assignments through `CLOSE_SESSION = 0x1B`, but
`djinn/wire/transport/protocol.py` also assigns `COMPARE_AND_SWAP_STATE = 0x1C`
and `EXECUTE_STATE_PROGRAM = 0x1D`. The next genuinely free byte is `0x1E`.
Reconciling the ledger is a prerequisite for any negotiated successor, since the
ledger is the artifact a reviewer would consult to check that no byte moved.

The existing `djinn.private-state/v1` export bundle — which
already has a canonical manifest, per-tensor hashes, SHA-256 coverage, and
fail-closed bf16-preserving dtype decoding — is the base for
`djinn.continuation/v1`; the extension adds the storage graph, view descriptors,
and metadata schema. No existing byte moves and no v2 semantics change.

## 13. Implementation status

**Steps 1-4 are implemented and their gates have passed** (see §14 for what
remains).

- `djinn/core/continuation_bundle.py` — `djinn.continuation/v1`: unique-storage
  graph, view table, closed metadata type system, declare-and-refuse for
  generators, canonical header + contiguous payload + SHA-256, and restore rules
  that allocate each storage once and rebuild views with `set_`.
- `tests/test_continuation_bundle.py` — 47 CPU tests plus three GPU tests; F1–F4,
  F7 and F8 all pass.

**Hardened after audit (finding 4).** The bundle was a correctness prototype
with a fail-open edge and no resource bounds. Now:

* **Non-finite metadata is refused, at encode and at decode.** Metadata is the
  control plane — scores, counters, thresholds — where a NaN is a numerical
  failure. Tensor *values* are deliberately exempt by default, because `-inf` is
  ordinary content there (masked logits, log-probs of impossible tokens) and
  refusing it would reject correct continuations; `require_finite_tensors=True`
  opts in. Evidence for the split: all 110 Emformer beam scores across eleven
  chunks are finite, so the control-plane rule costs the real workload nothing.
* **Every bound is enforced at decode as well as build** — storages, tensors,
  payload bytes, metadata depth, node count, collection length, string and bytes
  size. A decoder that trusts its input has no bound at all, and decode is the
  hostile side.
* **Mixed-device bundles no longer flatten silently.** `device=None` restores
  each storage to its recorded device class; an explicit `device` over a
  mixed-class bundle is refused unless `allow_device_flattening=True` says the
  placement change is intended. The manifest records a device *class*, not an
  index, so a continuation stays portable between machines.

**Deferred with a measurement, not silently:** the transport still performs
several full copies (device→numpy→bytes→bytearray→device across six sites). For
a 5 MiB, 144-storage continuation the round trip costs ~56 ms — build 21.7,
join 16.1, restore 18.0 — against the ~84 ms per-boundary RTT overhead F10
measured. Transport copies therefore dominate that overhead. This is the
before-profile §4 asks for; it is not an efficiency conclusion.
- `djinn/core/transition_registry.py` — content-addressed registry, closed
  input/output schema language, and `admit_transition`, which resolves and
  validates a request but executes nothing.
- `tests/test_transition_registry.py` — 28 tests; F6 and F7 pass.

- `djinn/server/registered_transition.py` — admission, snapshot, execution and
  atomic publication, calling the existing store rather than changing it.
- `tests/test_registered_transition.py` — 21 tests; F5 and F9 pass, F5 stable
  over ten repeated runs.
- `scripts/djinn_emformer_rtt_gate.py` — the F10 admission gate.
- Artifact `artifacts/asplos/emformer_rtt_f10_20260815_1b52591` (F10 passing
  under derived identity, with **independently constructed decoders** in each
  arm). It supersedes `…_0fa5569`, which shared one decoder, and in turn
  `emformer_rtt_f10_20260815_74c0c7a`, whose transition digest was computed by
  the retracted identity scheme; that artifact is retained unmodified and is
  **non-authoritative**.

The two core modules are client-safe: importing either pulls in no
`djinn.server` module. Suites stand at 828 CPU and 22 GPU.

**The representation is what buys guarantee 4 without touching the store.** A
continuation occupies one store state per unique storage, holding that storage's
bytes as a 1-D contiguous `uint8` tensor, plus one manifest state. The store
canonicalises every value with `clone().contiguous()` — which is precisely why
layout and alias identity are lost today — but a 1-D contiguous `uint8` buffer is
*already* canonical, so the canonicalisation becomes a no-op and the view
topology is rebuilt above the store from the manifest. Manifest and storages are
published in one `compare_and_swap_many` call, so a reader sees the whole old
continuation or the whole new one.

**The stop condition did not fire.** F2 (an `nn.LSTM(200,200,2)` after
`flatten_parameters()` restores as **one** storage, not eight, on the A40) and
F4 (no bundle storage aliases caller memory) both pass, and a dedicated test
asserts them on a single bundle. Caller isolation (D1) and intra-continuation
aliasing (D2) are therefore reconcilable in this design; the negative result
contemplated in §13 is not the outcome.

**Step 2's identity claim was wrong and is retracted.** It said a transition
digest "is derived from its content, so distinct content can never share a
digest and rebinding is structurally impossible rather than guarded." An audit
falsified that, and the failure was the very one this registry existed to
prevent:

* identity was computed from caller-supplied `source` bytes, falling back to
  `inspect.getsource`. Both are *assertions about* content, not content. Two
  different callables registered under identical claimed source received one
  digest, and the second registration **silently returned the first
  implementation** — a caller registering `b` would execute `a`. That is the
  `ce4967e` model-cache aliasing failure, reproduced inside the fix for it;
* `inspect.getsource` returns identical text for every closure from one factory,
  so `make(2)` and `make(3)` collided with **no caller override at all**;
* registered schemas stayed mutable after hashing — a nested descriptor could be
  changed from `int` to `str` under an unchanged digest.

**Revised design.** Identity is now derived from the deployed artifact and
nothing the caller asserts: the marshalled code object (so an edit or a
monkeypatch changes identity), the defining module file's bytes and the
function's qualified name, declared dependencies resolved to versions and
`RECORD` *content* hashes, declared external `binds`, and the frozen schemas.
The `source` parameter is gone, so no channel exists through which content can
be asserted; `expected_digest` is verified against the derived identity and
never adopted as content. Closures, locally defined functions, lambdas and
builtins are refused rather than given an identity that cannot cover their
behaviour, and schemas are deep-frozen and depth-bounded. The registry also
refuses to return a different function object under a matching identity instead
of substituting it silently.

**Residual risk, stated not hidden:** behaviour depending on undeclared mutable
module globals is still not captured. Declaring it through `binds` is the
caller's obligation and the registry cannot detect the omission. The Emformer
gate declares its decoder binding for exactly this reason.

RNG is refused at *registration*, not only at admission, so INV-8 ("a transition
declaring generator consumption never executes") holds without depending on a
later check firing.

**Step 4: F10 passes. Emformer is expressible under the extended contract.**
The pinned streaming path was run twice from one post-warm-up snapshot -- once
natively, once with the entire continuation living in a `PersistentStateStore`
and every boundary a registered transition published through
`compare_and_swap_many` -- on byte-identical recorded features. All six §6 axes
match: output tokens, decoded text, final state, beam tokens, beam scores, and
the alias signature (identical digest `e73f0a4a…`, 126 storage groups, 20
zero-sized tensors on both arms). The decoded transcript is identical.

Two facts from that run bear on later steps:

*The unoptimized RTT path is about 3.3x slower per boundary than native* (median
~120 ms against ~36 ms). Every boundary currently round-trips the whole ~5 MiB
continuation through bytes. This is an honest measurement of an unoptimized
mechanism, not a performance claim in either direction, and it is precisely what
§4's profile-first work exists to address. It should not be quoted as a Djinn
result.

*The upstream streaming API mutates its state tensors in place.* That is
favourable -- in-place mutation is what preserves storage identity across a
transition (see the step-3 finding below) -- but it also destroyed the first
version of the gate, which snapshotted the post-warm-up state *after* the native
arm had already advanced it. The fix is to build the seed bundle immediately
after warm-up, where `build_continuation` copies the bytes out. Worth recording
because it is the exact hazard the caller-isolation guarantee exists to prevent,
met in the harness rather than in the contract.

**Step 3 found two limits that reasoning had missed.**

*New-storage allocation needs store work, not only contract work.* **Superseded
in step 4** -- see the representation note above; describing the storage graph
inside the manifest removed the requirement entirely, so C2 is now fully
relaxed and no store change was needed. The limitation as it stood in step 3
was: the manifest may grow or shrink freely, but the storage *set* cannot
change.
`compare_and_swap_many` publishes updates to states that already exist and has
no way to allocate one inside the same atomic commit, so a transition that adds
or drops a storage is refused rather than approximated. This is a real boundary
on the "guarantees preserved by not touching their implementation" argument:
everything else in step 3 is a call into the unchanged store, but this one item
would require changing it. Deferred, with an explicit refusal so it cannot
silently misbehave.

*An out-of-place transition over aliased views destroys the alias partition by
itself.* Given two views of one storage, an ordinary `a + delta` allocates two
independent results, so the storage set grows from one to two before the store is
ever involved. The refusal above catches it, but the lesson is that preserving
aliasing across a transition requires the transition to mutate in place — or a
later contract revision in which a transition declares its output alias
structure. Both behaviours are pinned by tests. This was found by writing a
perfectly ordinary transition body and watching it fail.

Two things were learned by implementing rather than reasoning:

- the F3 falsifier was mis-specified (see §11);
- digest validation necessarily fires *before* structural validation, so a
  tampered bundle is refused as tampered rather than as malformed. Exercising
  §8.10's structural rules requires a consistently-digested but semantically
  invalid bundle, which is also the realistic threat model: the digest protects
  transport integrity, not semantic validity.

Also observed: PyTorch cannot construct a negative-stride tensor at all
(`set_` raises "Storage size calculation overflowed"), so the build-time guard
against them is unreachable from a live tensor. The reachable path is a
hand-written wire bundle, and that is where the refusal is tested.

## 14. Implementation sequence and stop conditions

1. ~~`djinn.continuation/v1` bundle + restore rules; F1–F4, F8 must pass.~~
   **Done.** The stop condition (F2 unachievable without breaking F4) did not fire — that would mean D1 and D2
   are genuinely irreconcilable in this store, which is a publishable negative
   result about the design, not a bug to work around.
2. ~~Transition registry + digest binding; F6, F7 must pass.~~ **Done.**
3. ~~RTT execution inside the existing borrow/CAS pipeline; F5, F9 must pass.~~
   **Done.** Storage-set changes are refused and deferred to store work.
4. ~~Emformer transition registered; F10 must pass.~~ **Done**, artifact sealed.
5. **Next.** Re-run the v2 gate. F10 has passed, but the frozen v2 protocol
   §9.1 defines admission against "the contract as implemented at the recorded
   revision", and that contract has now changed. Whether the gate is re-run
   against the extended contract, and how that is recorded without rewriting a
   frozen protocol after seeing an outcome, is a protocol question to settle
   *before* the run — not something this DDR should pre-decide.
6. Only then: freeze a separate comparison protocol (v2 §12) and measure.

## 15. Open risks

R1. **Resolved during this DDR.** The concern was that a storage legitimately
larger than any single view would be falsely refused by §8.10's consistency
check. Emformer turned out to have no genuine shared storage at all (O4a), so
the case is not exercised by the first target. The check must still permit a
storage larger than the union of its views — that is legal in PyTorch — and must
represent zero-byte storages explicitly. Both are now stated in §8.5/§8.10.

R1a. Because the first target does not exercise alias reconstruction, F2 (the
LSTM flat-weight case) becomes the *only* real test of guarantee 4. It must not
be deferred on the grounds that Emformer passes without it.

R2. `flatten_parameters()` is re-run by PyTorch on module load and may reallocate,
so F2 must assert the invariant after a realistic module reconstruction, not only
on raw tensors.

R3. The registry moves Djinn's trust boundary. If registration cannot be
constrained in the intended deployment, alternative A's posture is stronger and
this DDR should be revisited rather than quietly loosened.

R4. Emformer's admission does not imply a performance win. H1 is a hypothesis;
the stringent v2 §12 decision rule may yield no advantage, and that outcome must
be reported as readily as a win.
