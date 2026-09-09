# T4 capability kill test — results

Protocol: `experiments/asplos_nnsight_substitution_protocol_v2_1.md`
(SHA-256 `348db3e138a8bb8134b1154e499c282d331fc4e2aa1b4f7d2c7e030d93a7d962`) §4.
Status: `evidence_only`. **Capability only — no latency, traffic or concurrency
result is reported here**, and none was computed.

## The boundary, made real

Protocol v2.1 requires an *adaptive* boundary: request A completes, the client
observes its result, and only then chooses request B's intervention. To make that
real rather than notional, **A and B run in separate client processes**. Process A
exits before B is launched, so nothing survives in client memory, no connection
persists, and B's intervention is chosen after A's result is on disk. This also
tests whether the client may disconnect between requests.

Model `distilgpt2` @ `2290a626…`, module `transformer.h.3`, one A40.

## Results

| | Djinn | Ray actor | NNsight egress+re-upload | NNsight recompute | NNsight bundled session |
|---|---|---|---|---|---|
| B references server-resident state from A | **yes** | **yes** | no | no | n/a — see below |
| activation crossed the wire | **no** | **no** | **yes**, 18,381 B each way | no (recomputed instead) | no |
| model or prefix recomputed | no | no | no | **yes**, full forward | no |
| client may disconnect between requests | **yes** | **yes** | yes, but state lives on the client | yes | no |
| state ownership / namespace | session-scoped | explicit `(session, state_id)` owner | none — a plain tensor | none | none |
| foreign session | refused, `StateNotFoundError` | refused, **`OwnershipError`** | n/a | n/a | n/a |
| stale generation | n/a in this path | refused | n/a | n/a | n/a |
| nonexistent / stale state id | refused, `StateNotFoundError` | refused, `StateNotFound` | n/a | n/a | n/a |
| idempotent retry | not exercised here | **yes**, replayed first outcome | n/a | n/a | n/a |
| cleanup | lease + explicit close | explicit close: 1 → 0 states; TTL expiry | client-side only | n/a | n/a |

### NNsight cannot express the adaptive case, demonstrated not asserted

Process A's saved activation came back as `device: cpu`, `type: Tensor`, with
`has_state_id_attr: false` and `has_handle_attr: false`. A search of the client
API surface for anything resembling a server-side reference returned only
`_remoteable_persistent_objects` — the startup-bound model/tokenizer table already
audited in results §5 — and an unrelated `_handle_overloaded_mount`. There is no
name by which request B can denote a value that request A left on the worker.

Both legal NNsight strategies work and agree bitwise
(`recompute_matches_reupload: true`, both reaching top-1 2986), so this is a
design boundary, not a defect.

**Bundled `session()` is classified separately, not scored as a pass.** It keeps
values server-side *within one request*, but every trace must be submitted before
any of their results is observed. That is incompatible with the adaptive boundary
by construction: the whole point is that B's intervention is chosen *after* seeing
A. It remains a useful incumbent mode for non-adaptive batches.

### Ray matches Djinn — and this is the decisive finding

A competent actor (`experiments/t4/ray_actor_arm.py`, **169 lines**) reproduces
every capability Djinn demonstrated: a fresh process reconnects by named actor
lookup, references A's activation by `state_id` with no egress, and gets
ownership checks, generation fencing, idempotent retry, stale-reference refusal,
TTL expiry and explicit cleanup. Its ownership refusal is *more* precise than
Djinn's: an explicit `OwnershipError` where Djinn returns `StateNotFoundError`
from a session-scoped lookup.

## Verdict against the frozen decision rule

Protocol v2.1 §5: *"Ray matches Djinn's semantics with comparable complexity →
narrow or abandon the generic lifecycle contribution."*

**That condition is met.** On the T4 capability axis:

- the incumbent NNsight/NDIF is **defeated** — it cannot express adaptive
  cross-request server-side state at all;
- the Ray actor is **not** defeated — it matches Djinn in 169 lines.

Two places where Djinn retains something the 169-line actor does not, recorded so
the comparison is not overstated in either direction:

1. **Lease-based cleanup on abrupt client death.** Djinn renews a session lease
   from the client and reclaims state when renewal stops. The Ray actor has TTL
   expiry, which is coarser: it cannot distinguish a dead client from a slow one
   any sooner than the TTL. Djinn's own contract already concedes the same
   ambiguity for network pauses.
2. **The application writes ordinary PyTorch.** Djinn's capture is
   `with djinn.capture_activation(model, "transformer.h.3")` around a normal
   `model(ids)` forward; the Ray arm requires the application to be restructured
   into actor method calls with explicit identifiers.

Point 2 is the transparency claim, and protocol v2.1 §5 already rules on it:
*"If Djinn's only advantage is syntactic resemblance to ordinary PyTorch, that is
unlikely to carry ASPLOS."*

## What this does and does not settle

It settles that **activation intervention cannot anchor the paper on a capability
argument.** Whether it can anchor one on a *quantitative* argument — traffic
avoided, memory retained, concurrency, crash-inclusive SLO — is T7/T8, and the
standing bound from the application screen is unfavourable: a full 48-site gpt2-xl
activation cache is 0.63% of weights at 128 tokens and 5.05% at 1024, so the
transfer Djinn avoids is small relative to the model both arms already share.

Neither the diffusion fallback nor T7/T8 has been started. No cross-arm
performance quantity has been computed.
