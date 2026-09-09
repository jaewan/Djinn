# Materialize hang — root cause, op-support matrix, and the fix gate

Date: 2026-08-03. Investigated on committed HEAD (206807d) in an isolated
worktree so in-flight edits couldn't colour the baseline. Reproducers:
`scripts/op_support_probe.py`, `scripts/persist_slice_repro.py`,
`scripts/park_slice_repro.py`. Artifact: `artifacts/asplos/op_support_20260803/`.
Every op runs in its own client subprocess with a hard wall-clock kill, so a
300s worker hang costs seconds.

## What was reported vs what is true
The ut session reported "the worker hangs 300s on `aten::__getitem__` instead of
refusing," and a code read suggested a silent pass-through in
`hybrid_executor._execute_operation` (`else: return inputs[0]`). **Measurement
contradicts both, and pins a narrower, real trigger.**

### Op-support matrix (fresh remote tensor, materialize path)
| verdict | ops |
|---|---|
| OK (correct) | mul, add, matmul, gelu, **getitem**, transpose, sum, relu, softmax, sub |
| REFUSED (fail-closed, ~3s, `RemoteExecutionError`) | reshape, div, cat |
| SILENT_WRONG | (none) |
| HANG | (none) |

So on the general path: getitem/slice **works**, unsupported ops **fail closed
cleanly**, and the `_execute_operation` silent pass-through is **not reachable**
(that executor is legacy/dead on the live materialize path). My earlier
"silent-wrong / getitem-hangs" root cause was reading dead code — corrected.

### The real trigger: slice over a persistent-state-handle subgraph
`park_slice_repro.py` (512 MiB persist → IO_WAIT → idle → COMPUTE → materialize):
| program | result |
|---|---|
| `(h.as_lazy()*2)` full materialize | **OK, 3.5s** |
| `(h.as_lazy()*2)[:4]` | **HANG, >40s** (inner 10s timeout did not fire) |

And `persist_slice_repro.py` shows `(persist*2)[:4]` on a **small** tensor works.
So the trigger is the **composition**: a `getitem` applied to a subgraph whose
input is a **`state_input`** (worker-resolved from the persistent-state store,
`lazy_tensor.py:2462`). getitem on a *fresh* remote tensor is fine; getitem over
a *state-input* subgraph produces no worker result and does not refuse.

## RESOLUTION (2026-08-03) — root cause refined + non-frozen fix applied

Parallel path-tracing (both dispatch paths) refined the root cause: the fresh
path is **not** gated by an op-support check — unsupported ops fail closed simply
by RAISING inside the dispatcher (→ worker writes ERROR 0x05 → client
`RemoteExecutionError`). `getitem` is a *supported* op, so it does not raise. The
state-input case is therefore a **worker-side stall**: the inline synchronous
executor at 512 MiB + parked-restore + slice returns neither RESULT 0x04 nor
ERROR 0x05 and raises no exception, so **no op-level gate can convert it to a
refusal**. The only client-observable fail-closed mechanism is a **bounded
response timeout** — which was the (non-frozen) amplifier defect all along.

**Applied (non-frozen, no deviation):** `lazy_tensor.py` no longer hardcodes
`timeout=300`; `coordinator.execute_remote_subgraph` resolves the timeout from
`performance.operation_timeout` (config default still 300 s, so M0/M1 large-
subgraph paths are byte-unchanged; callers/tests lower `GENIE_OPERATION_TIMEOUT`
to force a fast surface), and the timeout message now names the real cause
(no-result / possible stalling op over a state input) instead of blaming size.

**Verified (A100, gpu0 lock):** `park_slice_repro` slice case HANG >40 s →
**fail-closed in ~10 s** with the new clear `RemoteExecutionError`; full
materialize stays OK (~3.5 s); op matrix unchanged (10 OK / 3 REFUSED / 0
SILENT_WRONG / 0 HANG, `op_support_postfix_20260803`).

**STILL OPEN — worker wedge (owner, frozen).** A recovery probe (a good request
issued AFTER the slice case, same server) returns `RemoteConnectionRequiredError`:
the synchronous executor stall **blocks the server event loop**, so the worker is
unusable for subsequent requests — a DoS-class issue on the multi-tenant claim.
The client is now fail-closed, but the *server* is not. The proper fix bounds
worker-side execution so it emits 0x05 and the loop survives (e.g. run the
executor under `asyncio.wait_for`), but that is FROZEN `server.py` **and must not
break the no-`await`-in-forward hook-isolation invariant (red-team #5)** — so it
needs careful design + a deviation, and is deliberately left to the owner rather
than rammed in here. Also still open: WHY getitem-over-restored-parked-state
stalls at all (deadlock vs uninterruptible copy) — a deeper frozen diagnosis.

## Two defects (original analysis)
- **Defect A (correctness/robustness, the hang).** The state-input subgraph path
  lacks the fail-closed handling the fresh-tensor path has: an unsupported/unhandled
  op over a `state_input` neither computes nor raises — the worker returns nothing.
  Fix: apply the same op-validation / fail-closed refusal on the state-input
  subgraph path that reshape/div/cat already get on the fresh path. (Locate the
  divergence between the two dispatch paths; likely the worker 0x03 /
  state-input handler in server.py — FROZEN, owner + deviation.)
- **Defect B (amplifier, non-frozen).** `lazy_tensor.py:2554` hardcodes
  `timeout=300` for `execute_remote_subgraph`, ignoring config /
  `GENIE_OPERATION_TIMEOUT`, and the surfaced message blames subgraph *size*. So
  any subgraph failure is a 5-minute wait with a misleading cause. Fix: honour the
  configured operation timeout (or a sane subgraph default) and make the timeout
  message name "no result — possible unsupported op," not size. `lazy_tensor.py`
  is NOT frozen → freely fixable.

## Assessment against the plan (DIRECTION_MEMO v2 / skeleton)
- **Not MVP-experiment-blocking.** No MVP figure submits a slice-over-parked-state
  subgraph; the hero (client fan-out), residency curve, capacity, and M0/M1 use
  model invocation + persist + parking + supported ops. C2's activation patching
  runs on the worker forward (hooks), not a client subgraph.
- **But it dents C2 (transparency) and C4 (fail-closed / reproducibility).** A
  "transparent unmodified-PyTorch" client that hangs 5 min on
  `parked_state[...]` is a bad artifact-eval surprise, and Defect A is a
  fail-closed-contract violation on the state-input path. **Fix before submission**,
  parallel to (not blocking) MVP work.
- **Scope decision surfaced by the matrix:** reshape/div/cat currently *refuse*
  (fail-closed — good, honest), but they are common. C2 must either scope the
  claim ("supported op set S; unsupported fail-closed with a clear error") or
  broaden S. Either is defensible; silent-wrong/hang is not.

## Regression gate (for the owner's fix)
Re-run all three probes after the fix. The fix is correct when:
1. `park_slice_repro.py` → `(h.as_lazy()*2)[:4]` REFUSES fast (or works), never HANGs.
2. `op_support_probe.py` → still 10/13 OK, 3 REFUSED, 0 SILENT_WRONG, 0 HANG.
3. Defect B: an unsupported subgraph refuses within the configured timeout, with a
   message naming the cause, not size.
