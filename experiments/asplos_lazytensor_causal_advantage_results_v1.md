# LazyTensor causal advantage — A1/A2 results

Protocol: `experiments/asplos_lazytensor_causal_advantage_protocol_v1.md`
(SHA-256 `ded289bf8dc35be00c7c5a2077dbc32f6ecc6d0ddd148ffa4946cf1c7693c0eb`).
Status: `evidence_only`. Artifact:
`artifacts/asplos/lt_batching_ablation_20260818`.

## A1 vs A2 — does capture reduce remote requests?

Requests counted at the transport boundary from worker-authored capability
receipts, one per executed subgraph, not from client counters. Chain of 16
elementwise operations on 64×64 remote tensors.

| arm | remote requests | operations | batching factor | elapsed |
|---|---:|---:|---:|---:|
| A1 eager (constructed control) | 17 | 16 | 0.94 | 0.210 s |
| A2 lazy capture | **1** | 16 | **16.0** | 0.057 s |
| **reduction** | **17×** | | | 3.7× |

**F1 does not fire.** Capture demonstrably batches: sixteen operations reach the
worker as one subgraph execution.

## Three caveats, stated because they bound what this result is worth

1. **The eager control is constructed, and the comparison is close to
   tautological.** Djinn has no native per-operation eager mode, so A1 was built
   by materializing each intermediate to the client and re-entering the remote
   domain through the documented `persist`/`as_lazy` path. Forcing a boundary per
   operation necessarily costs a round trip, so "capture avoids per-operation
   round trips" is close to true by construction. The number is real; its
   evidential weight against a *competent alternative* is small.

2. **The two arms did not compute the same values.** Each arm seeds
   `torch.randn` on the remote device independently, so the checksums differ
   (32.56 versus −1383.60). This ablation measures request counts, and that
   measurement is unaffected, but it establishes **nothing** about numerical
   agreement between the arms. A seeded-input variant is required before any
   correctness statement is made from this harness.

3. **The decisive comparison is still ahead.** A programmable Ray actor can also
   submit a whole tensor program in one call and therefore also batch. So A2's
   17× is not evidence against the real baseline — it is evidence against a
   strawman that nobody would build. Per the protocol, the load-bearing falsifier
   is **F2**: whether a programmable Ray actor requires no more application
   restructuring than Djinn under the frozen AST rule.

## What this licenses

It licenses continuing to A4, and nothing else. It does not license describing
LazyTensor as the architectural centrepiece: the protocol is explicit that
reducing requests relative to an eager control it constructed is insufficient,
and that the question is restructuring against the system a competent engineer
would build.

---

# CORRECTION — 2026-08-18, same day, after external review

## The F1 verdict is withdrawn; the mechanism observation stands

The original line is preserved rather than deleted:

> ~~**F1 does not fire.** Capture demonstrably batches~~
> — *withdrawn: stronger than protocol v1 supports.*

**Replacement, and the only thing this run establishes:**

> Capture batching was observed: existing LazyTensor capture placed sixteen
> additions into one submitted subgraph. A confirmatory F1 verdict is
> **unavailable under protocol v1.**

Five reasons, all of which v1 fails to close:

1. **"Materially above" has no numerical threshold in v1.** The protocol names the
   comparison but never fixes the bar, so no verdict can be read off it.
2. **The 17× is inflated.** The eager arm's receipts are 16 with
   `operation_count == 1` plus **one with `operation_count == 0`**. The natural
   comparison is sixteen operations in **16 execution requests** versus sixteen in
   **one** — a **16×** ratio, not 17×.
3. A1 is a constructed control; Djinn has no native eager mode.
4. Inputs were unseeded and differ between arms.
5. One timing observation, on loopback, and a programmable Ray program executes
   the same chain in one request too.

## Everything in this file is development evidence

Neither the protocol nor this artifact was committed when the experiment ran, and
the artifact carries no manifest or environment provenance. "Frozen before the
experiment" is therefore a content-hash assertion, not a repository-auditable
prospective freeze — the same weakness previously recorded against the census.
Until the chain is committed and the artifact sealed, nothing here may be cited as
confirmatory.

## The Ray baseline was not yet the strongest baseline

Two identity defects were found by review in `experiments/lt/ray_tensor_service.py`
and are **now repaired**:

- `close_session()` popped the generation counter, so reopening a session id
  returned to generation 1 and stale requests from an earlier incarnation became
  valid again. Repaired with a high-water mark that never decreases.
- Receipts were keyed `(session_id, request_id)`, excluding the generation, and
  survived session closure, so an old outcome could be replayed into a new
  incarnation. Repaired: the key now binds the generation, and receipts are
  dropped on close.

This is the same identity hazard G4 recorded against Djinn's own fencing path,
reproduced in my own baseline. Until the guarantee matrix and plants are run, the
Ray arm is a **promising development baseline, not a validated one**.

A reusable client facade (`experiments/lt/ray_client_facade.py`, 68 lines) has
also been added, because charging the Ray arm for raw actor calls while Djinn's
equivalents sit inside its framework biases F2 toward Djinn regardless of how the
setup asymmetry is fixed.

## Standing conclusion

Supported: **LazyTensor batches a captured operation chain.**

Not supported: **LazyTensor materially reduces application restructuring relative
to a competent programmable Ray/PyTorch system.** That requires protocol v1.1 with
explicit thresholds, a validated baseline, and a sealed recount.
