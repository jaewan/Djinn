# Prospective LazyTensor causal-advantage protocol v1.2

Status: **FROZEN** 2026-08-18, before the identity repairs it specifies were
implemented, before any plant was written, and before any count was read.

Supersedes `experiments/asplos_lazytensor_causal_advantage_protocol_v1_1.md`
(SHA-256 `23960b5cc718fac10f19884e2f11107a779626b6615ad9d5748561aa187cc08d`),
preserved unmodified, which supersedes v1
(`ded289bf8dc35be00c7c5a2077dbc32f6ecc6d0ddd148ffa4946cf1c7693c0eb`).

Everything in v1.1 stands. v1.2 adds only what external review found still open
in the Ray baseline's identity coverage. **This is the project's recurring
lesson applied once more: every identity must state what it covers, and
`(session_id, generation, request_id)` still does not cover the request.**

## 1. Complete request identity

`(session_id, generation, request_id)` does not bind the request's **content**.
Reusing a request id within one generation with a different program, inputs,
handles, model key, or `keep` flag silently replays the earlier result.

**Required:** the service stores a canonical digest of the complete request —
program bytes, handle id list, inputs, model key, `keep` — beside the receipt,
and **refuses** a later request that reuses `(session, generation, request_id)`
with a different digest, rather than replaying.

*Plant P1:* reuse one request id in one generation with a different program, and
with a different input; both must be refused. A replay is a failure.

## 2. Generation-fenced close

`close_session(session_id)` carries no generation, so an old client can close a
newer incarnation of the same logical session.

**Required:** `close_session(session_id, generation)` validates the generation and
refuses a stale caller. The facade passes its own generation.

*Plant P2:* a client holding generation *g* attempts to close a session that has
been reopened at *g+1*; the close must be refused and the newer session must
remain usable.

## 3. Handle adoption semantics, stated explicitly

Handles bind to `session_id`, not to a generation, so a reopened session can
reach handles created by an earlier incarnation. That is either reconnection or
stale-state leakage, and the choice must be explicit and **identical across
arms**.

**Decision, fixed now: handles are session-scoped and adoption across generations
of the same session id is ALLOWED.** This matches the behaviour Djinn already
demonstrates — T4 showed a fresh Djinn client process adopting an activation by
identity under the same session id
(`artifacts/asplos/t4_capability_sealed_20260818`). Choosing the stricter rule for
Ray alone would hand Djinn a capability difference that is an artifact of my
baseline's configuration rather than of either design.

Consequence, stated so it is not mistaken for a gap: the generation fences
**request admission**, not handle ownership. A stale generation cannot submit
work; a reconnecting client at a newer generation can resume the session's state.

*Plant P3:* reopen a session without closing, and confirm the new generation
reaches the prior handles **and** that a request submitted at the old generation
is still refused.

## 4. Restart scope, stated rather than implied

The generation high-water mark lives in **actor memory**. It does not survive
actor loss, and neither do handles, receipts or the model cache. **No durable
restart fencing is claimed for either arm**, and none may be reported: Djinn's own
contract already records that sessions do not survive a worker restart. Any
cross-restart claim would require external persistence that neither arm has.

*Plant P4:* none. There is nothing to plant against a property neither arm
claims. This absence is recorded rather than left as an untested row.

## 5. Existing-actor configuration validation

`get_if_exists=True` attaches to a live actor whose dtype, model revision or
attention implementation may differ from what the caller asked for, silently
changing the numerical regime — precisely the class of defect the NDIF bf16
audit turned up.

**Required:** the service exposes its configuration, and the facade validates
dtype, model/runtime identity and attention mode on attach, refusing a mismatch.

*Plant P5:* attach with a dtype differing from the live actor's; the attach must
be refused.

## 6. Interface hygiene

`RemoteSession`'s `namespace` parameter is currently accepted and unused. It is
**wired into actor lookup** before the interface is frozen; an accepted-and-
ignored parameter is a silent correctness trap.

## 7. The sealed pass, in this order

1. Freeze the three-or-more programs **and their selection rationale**.
2. Implement identical seeded inputs, dtype, shapes, outputs, and a server-side
   W2 for both arms.
3. Complete the guarantee matrix and all plants.
4. **Dry-run every plant without executing the count.**
5. Freeze and **commit** both implementations, facade, spans, hashes, workload
   definitions, counting script and decision logic.
6. Only after that commit, run the AST count and the confirmatory experiments.
7. Seal results, manifests, environments, outputs and plant records together.

## 8. Program selection

At least three programs. **No program may be selected because Djinn supports it.**
At least one must stress **views/aliasing and in-place mutation**, or F4 remains
largely vacuous — the elementwise chains used so far exercise neither.

Selection rationale is recorded per program before either arm is written.
