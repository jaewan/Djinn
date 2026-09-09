# G2 + G3 — prior art measured, and the composed-baseline seam

Date: 2026-08-17. Protocols: `experiments/djinn_g1_prior_art_baselines_v1.md`
and `experiments/djinn_g3_composed_seam_v1.md`, both frozen before their
harnesses. Artifact: `artifacts/asplos/g2g3_prior_art_seam_20260817`.

## Headline: the thesis survives, narrowed — and G3 found a gap in Djinn

**1 of 2 seams counted.** The composed baseline is not equivalent to Djinn on
exactly-once-over-versioned-state. It **is** equivalent on state/identity
pairing — because **Djinn has the same hole**.

That second result is the more valuable one, and it exists because the
experiment was written to be able to fail against Djinn.

## G2 — prior art, measured rather than read

TorchSnapshot was installed into a **throwaway venv** so the study environment's
frozen record stays untouched. Combined with G1:

| system | D1b alias fidelity | mechanism |
|---|---|---|
| `torch.save`, one call | **prevents** | pickle memoisation records a shared storage once |
| `safetensors` | **refuses to save** | raises: shared memory "will lead to duplicate memory on disk" |
| `torch.distributed.checkpoint` | **does not carry** | loads into caller-allocated tensors |
| **`torchsnapshot`** | **does not carry** | 6 groups → 11, values equal, no relevant warning; restores into caller-provided `Stateful` objects, structurally the same as DCP |

**Two of the four serialization systems do not carry topology at all**, and both
for the same architectural reason: they restore *into* structures the caller
already built. One refuses structures that have sharing. One preserves it as a
side effect, within a single call.

### The execution domain, also measured

D3 lives in the execution domain, so the right comparison is not a serialization
library at all. **Ray 2.57** was installed into the same throwaway venv and
tested directly:

| | |
|---|---|
| expected after one step | −0.5 |
| **final state** | **−1.0** |
| double applied | yes |
| silent | yes |
| request-level dedup API | none |

Recorded as **in scope**, not out of scope: Ray *is* an execution system and
exactly-once is squarely in its domain. It retries and reconstructs by lineage,
and does not dedupe at the request level, so a client retry re-executes against
the actor's current state. This matches Ray's own documented position that
exactly-once is not guaranteed for tasks with side effects — **measured here
rather than asserted from the docs.**

That materially strengthens D3. It is not merely "a checkpointer does not do
execution"; the leading distributed execution framework for Python ML does not
provide this either.

### Orbax — the property does not exist in that framework

Measured with JAX 0.11 / orbax-checkpoint. Natively `a` and `b` are the same
object over the same buffer; after an orbax round trip they are **different
objects with different buffers**, so the sharing is lost. And it **does not
matter**:

```
write_through_one_visible_in_other: false
```

**JAX arrays are immutable.** Sharing a buffer has no observable semantics
because no write can propagate, so the failure D1 describes *cannot occur* in
that framework.

**This scopes the D1 claim, and the scope is not small.** D1 is specific to
PyTorch's mutable-tensor-over-shared-storage model. Orbax is not a comparable
baseline; it is a system in which the problem was designed away. Any write-up
that presents D1 as a general checkpointing deficiency would be wrong.

### CRIU / cuda-checkpoint — analysis only, not tested

Neither is installed here and `cuda-checkpoint` needs driver support and root, so
this is **reasoned, not measured**, and is marked as such.

Process-level checkpointing snapshots memory verbatim, so it preserves storage
aliasing **trivially and perfectly** — better than any serialization library
tested. For D1 specifically it is the strongest possible baseline.

What it trades: whole-process granularity (no selective state, no per-session
continuation), no content-addressed identity, no versioning, and no execution
semantics, so D2 and D3 are outside it entirely.

**So D1's honest scope is structured, selective state capture** — not "nobody
preserves aliasing", which process checkpointing plainly does.

Still unexamined: the registry domain (HF hub, MLflow), for which the content-hash
baseline in F14/G3 stands in but is not the real article.

## G3 — S1 counts

| | |
|---|---|
| baseline asked for delta | **99.0** |
| baseline received | **1.0** — the stored result of a *different* request |
| silent | yes |
| Djinn | `StateTransitionCollision: transition step-47 was reused with different bytes` |

The composed baseline keys idempotency on the operation id — the ordinary choice,
and the one **this project itself made** (Section 9 blocker 1). Djinn's receipt
is keyed on a digest covering the complete request, including `expected_versions`
and the inputs, so a different request cannot be answered with a stored result.

**This seam is real: composition on this axis is not equivalent.**

## G3 — S2 does not count, because Djinn fails it too

State produced under model M1, restored into a path running M2. The composed
baseline accepts: the model hash check passes (M2 *is* M2), the checkpoint loads
correctly, and **nothing checks the pairing**. Local invariants hold; the global
one does not.

**Djinn accepts it as well** — with `djinn_transition_digests_differ: True`. A
continuation records session, continuation id, version, storage topology and
metadata. It does **not** record which transition produced it, so nothing
notices.

This is a genuine gap and it is now recorded as identity-coverage **row 4, gap
3**, with a `xfail(strict=True)` test, so closing it fails the suite and forces
the record updated in the same commit.

**It is not simply a bug.** A session may legitimately run more than one
transition over one continuation — training and evaluation, or a corrected
implementation after a fix — and binding a continuation to a single producer
would forbid that. What is indefensible is the present state, where the pairing
is neither recorded nor checkable by a caller who wants it. The two options
recorded: expose the producing digest and leave enforcement to the caller, or add
an optional `expected_producer` so callers who need the guarantee can ask, which
mirrors how `allow_device_flattening` already works.

## What the thesis may now claim

Narrower than F14 suggested, and defensible:

> **Exactly-once execution over versioned state.** A receipt keyed on the
> complete request — state versions and inputs included — so a retry cannot be
> answered with the outcome of a different request. Composing a checkpointer with
> an idempotency key does **not** give this, because an ordinary idempotency key
> does not cover the state the request expected.
>
> **Storage topology as a checked part of the format.** Two of four serialization
> systems do not carry it, one refuses structures that have it, and one preserves
> it as a side effect within a single call. None records and verifies it.

What it may **not** claim: that Djinn ties state to the identity of the code that
produced it. It does not, and G3 is how we know.

## Honest scorecard for Phase G

- **G1**: 1 of 3 in-scope cells already covered by an incumbent → D1's claim narrowed.
- **G2**: torchsnapshot measured (behaves as DCP does) and **Ray measured** —
  it does not provide exactly-once either. Orbax and CRIU still unexamined.
- **G3**: 1 of 2 seams. The conjunction is necessary on one axis, not on the other.

Phase G was supposed to sharpen or kill C3. It did both in part: it removed two
overstatements and added one gap, and what is left is smaller and better
supported than what it started with.

## Still open

Phase B (holdout validity), Orbax and CRIU. **Phase H is now closed** — H1
established the properties at 2 GiB and at 4000 structures, where everything in
Phase G itself is six tensors of four floats. And nothing in Phase G addresses whether
any deployment *wants* the conjunction, which the screen says remains
unestablished for every workload examined.
