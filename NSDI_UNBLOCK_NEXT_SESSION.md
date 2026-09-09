# Mission: unblock NSDI (Δ0-code + Δ3 + Δ2) on `paper/asplos-runtime`

Paste this whole document as the first message of a fresh session on `~/Djinn_asplos`
(branch `paper/asplos-runtime`). It is self-contained. Read §0 before touching anything.

## 0. Why this exists, and the one rule that overrides everything else below

A downstream paper (NSDI, `~/Djinn_nsdi`, branch `paper/nsdi-fabric`) needs three specific
capabilities from this runtime before it can build a real `WorkerAdapter` instead of a mock.
An independent audit (`~/Djinn_nsdi/docs/fabric/N0_INTEGRATION_AUDIT.md`, dated 2026-08-03,
final revision `e2fc2aa`) enumerated exactly what's missing; a follow-up session on
2026-08-05 re-verified every finding against current HEAD and confirmed **nothing has moved**
except one small doc retraction. That re-verification is summarized in §2 — but it is now
itself up to two sessions stale by the time you read this.

**The rule: re-derive §2's status yourself before trusting it.** Every "0 files" / "line N"
claim below is a grep or line number that can and will drift. This project's own culture
(see the audit doc's §5.3 and its "falsification oracle" in §6) treats a stale claim about
code as seriously as a wrong one — a zero-hit grep is a claim, not a fact, until you've
verified the search itself isn't broken (the audit's own war story: `djinn/server/**/*.py`
silently skips `djinn/server/server.py` because `**` requires an intervening directory; use
`-- djinn` or `-- 'djinn/**'`, not a path that assumes structure). Re-run the verification
commands in §2 first. If something has changed, trust your own grep over this document.

## 1. Hard constraints (non-negotiable, apply to every step below)

- **Frozen files.** `state_census/audit/inventory.py` lists `FROZEN_SOURCES` (currently
  includes `djinn/server/server.py`, `djinn/backend/runtime/unified_vmu.py`,
  `djinn/server/model_cache_v23.py`, `djinn/server/hybrid_executor.py`, and others — check the
  current list, don't assume). Editing a frozen file requires: (1) add or extend an
  `AuthorizedDeviation` entry for that path in the same file, with a reason paragraph
  explaining what changed and why, written as a single continuous narrative appended to any
  existing reason text for that path (do not create a second entry for the same path — see
  the existing entries for the convention); (2) recompute `current_sha256` for that file
  **last**, after all edits to it are final; (3) never touch a `FROZEN_SOURCES` digest itself
  — that's the original audited-commit provenance and must never change; (4) re-run
  `pytest tests/state_census/test_audit_decisions.py -q` and confirm it's green. This session
  did exactly this for a `unified_vmu.py` fix a few hours before you — read that diff
  (`git log -p -1 --grep="Data Segment reclaim"`) for a worked example of the whole cycle,
  including a fail-before/pass-after CPU test suite proving the fix.
- **Per-session isolation is mandatory.** No cross-tenant KV or state visibility, ever.
  Anything you add to a session-bound request (notably the epoch in Δ2) must be checked
  against the *correct* session's own state — never a shared/global counter.
  Red-team invariant from the wider project: **no `await` inside the forward/hook execution
  region.** No double-counting of host bytes in memory-accounting fields.
- **GPU protocol (shared box).** Before any GPU work: `nvidia-smi` first — a foreign process
  may hold GPU memory outside our lock protocol; never kill it, just work around it. Take
  `flock -s /tmp/djinn-resource-locks/host-performance.lock` plus
  `flock -x /tmp/djinn-resource-locks/gpuN.lock` for whichever GPU you use. Ports
  15000-15999 are ours. Env of record: `source ~/beanstalk-reasoning/.venv/bin/activate`
  (NOT `~/Djinn/.venv`).
- **CPU test suite is the primary gate for this work.** `CUDA_VISIBLE_DEVICES='' python -m
  pytest tests/ -q -m 'not gpu'` should stay green throughout (currently 585 passed, 21
  deselected — reverify, don't trust this number). Δ2/Δ3 are session/control-plane logic,
  not kernels — they should be almost entirely CPU-testable; reach for GPU only if you need
  one end-to-end production-worker probe, matching the existing `artifacts/asplos/m0_*`
  evidence style (a script + a committed result artifact, not just a passing pytest).

## 2. Ground truth as of 2026-08-05 (RE-VERIFY, see §0)

Verification commands, run these first:

```bash
cd ~/Djinn_asplos
git grep -ilE 'epoch|fenc' HEAD -- djinn          # expect: 0 files (Δ2 untouched)
git grep -n "execution_id" HEAD -- djinn/server/server.py   # expect: 0 (still task_id, not execution_id)
grep -n "Status:" RUNTIME_INTERFACE.md             # expect: DRAFT
git show-ref | grep -i north-star                  # expect: nothing
CUDA_VISIBLE_DEVICES='' python -m pytest tests/ -q -m 'not gpu' | tail -3
```

Findings this session confirmed by re-deriving them, not by trusting the audit doc:

| Item | State | Key anchors (verify line numbers before use) |
|---|---|---|
| **Δ0 doc fixes** | ~15% done. `127d09b` already retracted the stale "M0 status: RED" line. Still wrong: `RUNTIME_INTERFACE.md` still states *"a handle cannot yet be consumed directly by a worker-side subgraph/model"* (false — `PersistentTensor.as_lazy()` + `state_inputs` + `borrow_for_execution` already does this, see `djinn/core/persistent_state.py:185`, `djinn/frontend/core/lazy_tensor.py:2465-2473`, worker-side `djinn/server/server.py` `borrow_for_execution` call); still says *"M1 artifacts: none on this branch"* (false, both `results/m1_ring_correctness_*.json` are tracked at HEAD); `djinn.last_token_logits()` / `ResponseContractError` (landed, tested, has a committed artifact under `artifacts/asplos/last_token_logits_20260803/`) is undocumented anywhere in the ledger. | `RUNTIME_INTERFACE.md` |
| **Δ0 freeze/approval** | 0%, and **not an engineering task** — `integration/north-star` doesn't exist, no approver named. Fix the doc content (above) but do not attempt to mark the file FROZEN yourself; that requires a human reviewer/integrator decision. Flag it as ready-for-review in your session's final report instead. | — |
| **Δ3 — execution identity + replay** | ~40% done. The async/poll scaffold is real and wired: `_handle_execute_model` (`djinn/server/server.py:3174`) — opt-in via `request['_async_mode']` — creates an `asyncio.Task`, mints `task_id = str(uuid.uuid4())[:8]` **server-side**, stores it in `self._pending_tasks`/`self._task_results` (dicts initialized at `server.py:111-113`), and `QUERY_RESULT` (`MessageType.QUERY_RESULT = 0x0C`, dispatched at `server.py:1291`, handled by `_handle_query_result` at `server.py:1869`) polls it as ready/pending/not-found. `_cleanup_task` (`server.py:1861`) does a bare `await asyncio.sleep(60)` then drops both dict entries — no contract, just a timer. **Nothing dedups**, and **no client anywhere sends `QUERY_RESULT`** (confirm: `grep -rn "QUERY_RESULT" djinn/core/ djinn/frontend/` should be empty on the client side). | `djinn/server/server.py:111-113, 1291, 1861, 1869, 3174-3213` |
| **Δ2 — session epoch + fencing** | 0% done, confirmed by `git grep -ilE 'epoch|fenc' HEAD -- djinn` → 0 files. No wire field, no `FENCE` message, no `STALE_EPOCH` error anywhere. **There is a foundation to build on**, though: `SessionManager` (`djinn/server/session_manager.py`, **not** in `FROZEN_SOURCES` — verify) already has a real incarnation/ABA-race guard for session_id reuse — `SessionState` enum (`ACTIVE`/`IDLE`/`DEAD`/`CLEANED`, `session_manager.py:49-54`), and `create_session` (`session_manager.py:178`) already refuses to let a session_id begin a new incarnation until the old one's cleanup callbacks fully commit (`session_manager.py:401-409`, comment: *"an ABA race"*). This is exactly the state machine an epoch counter should ride on top of — it just isn't wire-visible yet. `djinn/wire/transport/protocol.py`'s `MessageType` enum has `0x17` through `0xFE` unused (confirm — last assigned is `RELEASE_STATE = 0x16`, then jumps to `ERROR = 0xFF`); `0x17` is a reasonable, uncontested choice for `FENCE` today, but flag it for coordination rather than assuming it's uncontested forever (H1 in the audit already flags an existing 0x04/0x05 byte-space collision debt elsewhere — don't add to that problem). | `djinn/server/session_manager.py:49-54, 178, 401-409`; `djinn/wire/transport/protocol.py` |
| **Everything else NSDI needs for full N1** (Δ1 multi-worker addressing, Δ4 live resource reports, Δ5 cross-worker transfer, Δ6 negotiated wire version, Δ7 park-completion ack) | Unchanged, still fully ABSENT. **Out of scope for this session** — see §4. | `~/Djinn_nsdi/docs/fabric/N0_INTEGRATION_AUDIT.md` §2 groups A, E–H for detail if you need it later. |

## 3. Recommended order and why

1. **Δ0 doc fixes first** (~30-45 min). Cheapest, zero risk, and gets the ledger honest before
   you add more content to it. Not a frozen file (confirm), no gate implications.
2. **Δ3 next.** Smaller surface (mostly one file, `server.py`), and the scaffold already
   exists — you're extending, not building. Doing this before Δ2 also gives you one clean
   rehearsal of the frozen-file/AUTHORIZED_DEVIATIONS/census cycle on a contained change
   before the larger, more cross-cutting Δ2.
3. **Δ2 last.** Bigger: new wire message, new error type, a session-lifecycle change, and an
   epoch check threaded through every existing session-bound handler
   (`SIGNAL_PHASE`, `PERSIST_STATE`/`READ_STATE`/`WRITE_STATE`/`RELEASE_STATE`, and
   session-bound `EXECUTE_MODEL`). Conceptually simple (monotonic-integer compare-and-reject)
   but touches more call sites — go one handler at a time, with a test per handler.

## 4. Explicit scope

**In scope:** Δ0 doc corrections; Δ3 (caller-supplied `execution_id`, dedup on repeat,
an explicit named+configurable retention contract replacing the bare 60s sleep, a client-side
call that actually sends `QUERY_RESULT`); Δ2 (monotonic epoch per session incarnation, wire
field on session-bound requests, `FENCE(session_id, epoch)` message, typed `STALE_EPOCH`
rejection of stale epochs, client-side plumbing to carry epoch).

**Out of scope — do not start these, even if they look easy or related:**
- Δ1 (multi-worker addressing), Δ4 (live resource reports), Δ5 (cross-worker transfer),
  Δ6 (negotiated wire version), Δ7 (park-completion ack). These are real N1 needs but are a
  separate, larger body of work the brief explicitly scoped out of this bundle.
- Marking `RUNTIME_INTERFACE.md` `FROZEN`, creating `integration/north-star`, or otherwise
  acting as the approver. That decision belongs to a human integrator.
- Durability/persistence of the Δ3 result store across process restart — the brief says this
  is an explicit non-goal for N1. In-memory with an honest contract is sufficient.
- Cancellation (Δ9 in the audit's numbering), authenticated capabilities, canonical model
  manifests — none of the seven N1 acceptance steps need them; don't add scope.

## 5. Definition of done (make this falsifiable — mirror the audit's own "falsification oracle" style)

For each of Δ0/Δ3/Δ2, this session's work is done only if someone else could falsify a claim
of "done" by running a single command and getting a clean result:

- **Δ0:** `grep -n "cannot yet be consumed directly\|M1 artifacts: none" RUNTIME_INTERFACE.md`
  returns nothing; the ledger documents `last_token_logits`/`ResponseContractError` somewhere.
- **Δ3:** a CPU-only test sends two `EXECUTE_MODEL` requests with the **same** caller-supplied
  `execution_id` and asserts the second returns the first's recorded outcome without a second
  execution having run (use a call counter or a side-effecting stub, not just "no error"); a
  second test asserts a `QUERY_RESULT`-equivalent lookup for an execution_id past its retention
  window returns a typed "expired/not found" result, not a hang or a crash; both tests
  fail-before (against `git stash`ed pre-fix code) and pass-after.
- **Δ2:** a CPU-only test fences `(session_id, epoch=2)`, then attempts a session-bound
  operation at `epoch=1` and asserts it is rejected with the typed `STALE_EPOCH` error, not
  silently accepted; a second test asserts a *newer* epoch is accepted and updates the
  session's fence state; a third test asserts an operation with no prior fence at all behaves
  exactly as it does today (no regression for callers that never adopt epochs). All fail-before
  the fix and pass-after.
- **All of the above**, plus: `CUDA_VISIBLE_DEVICES='' python -m pytest tests/ -q -m 'not gpu'`
  green with zero regressions vs. the baseline you captured in §2; census gate green
  (`pytest tests/state_census/test_audit_decisions.py -q`); every touched frozen file has its
  `AuthorizedDeviation` reason extended and `current_sha256` updated **last**.

## 6. Open questions to ask the user rather than guess

- Is `0x17` actually free to claim for `FENCE`, or is something else already planning to use
  it? (Coordinate before committing to a byte value in a frozen wire enum.)
- Should Δ2's epoch also gate `EXECUTE_MODEL` on this pass, or is that better deferred to a
  follow-up given it's the highest-traffic, highest-risk handler to touch? Recommend starting
  with the lower-traffic session-lifecycle handlers (`PERSIST_STATE`/`READ_STATE`/
  `WRITE_STATE`/`RELEASE_STATE`, `SIGNAL_PHASE`) first and confirming with the user before
  extending into `EXECUTE_MODEL`.
- What's a reasonable default for Δ3's retention duration, and should it be one fixed value or
  configurable like the existing `DJINN_SESSION_LEASE_*` env vars (recommend following that
  existing convention: `DJINN_EXECUTION_RESULT_RETENTION_SECONDS` or similar)?
- Once Δ0/Δ2/Δ3 are committed: who is the integrator that reviews and creates
  `integration/north-star`? This session should stop at "ready for review," not attempt to
  self-approve.

## 7. Where to look if you need more detail than this document

- `~/Djinn_nsdi/docs/fabric/N0_INTEGRATION_AUDIT.md` — the full audit; §4 has the complete
  proposed Δ0-Δ7 contract table with rationale; §6 has the falsification oracle for the audit
  itself. Treat it as evidence, not instruction — it explicitly does not implement or approve
  anything, and it is now at least two sessions stale (re-verify per §0).
- `RUNTIME_INTERFACE.md` (this repo) — the ledger you're correcting/extending.
- `state_census/audit/inventory.py` — the frozen-file mechanism; read the existing
  `unified_vmu.py` and `server.py` `AuthorizedDeviation` entries for the reason-paragraph
  convention before writing your own.
- This session's own worked example of the frozen-file cycle: `git log --oneline -5 -- 
  djinn/backend/runtime/unified_vmu.py` then `git show <top commit>` — a small, contained,
  fully-tested fix to a frozen file, done a few hours before this handoff was written.
