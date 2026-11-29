# Repository cleanup — 2026-10-03

The user authorized removal of unnecessary documentation, code and files.
This cleanup consolidates the reading route and removes superseded material;
it does not select new research work or change public execution contracts.

## Scope and preserved work

Before editing, the tree had 110 modified tracked files, 248 untracked entries
and one existing tracked deletion. An external snapshot preserved 2,344 non-artifact
source/document files (28,947,053 bytes), the original Git status and binary diff.
The backup was created before cleanup and is outside this worktree:

`/home/anna_yoon/Djinn_repository_cleanup_20261003/`

- `BEFORE.json`: original file sizes and SHA-256 hashes.
- `before/`: exact pre-cleanup source/document bytes, including untracked work.
- `REMOVALS.json`: individual removals, helper locations and generated-cache census.
- `git-status-before.txt`, `git-diff-before.patch`: pre-existing working-tree state.
- `tests-before.log`: pre-cleanup baseline, including existing failures.

This is not a backup of raw experiment data. The approximately 191 GiB artifact
tree remains in place, including failed acquisitions, frozen source and reports.
No artifacts, model assets, external private study packets or dependencies were
removed. No commit, reset, rebase or broad Git clean was performed.

## Changes

README, current status and agent entry points now route to supported profiles,
current evidence and the recorded research pause. Older master plans remain
explicitly historical because they contain unique evidence and citations.
The document index classifies the new route and removes deleted entries.
Markdown links to removed snapshots point to this recovery record.

Four private helpers had no repository callers, string-based references or
applicable dynamic dispatch after source review. Their definitions were removed:

- `djinn/server/hybrid_executor.py`: `_extract_kv_from_model` (35 lines).
- `djinn/server/optimizations/optimization_executor.py`: `_is_cacheable_tensor` (21 lines).
- `djinn/optimizations/graph_local_lifecycle.py`: `_static_candidate_unique_bytes` (20 lines).
- `djinn/server/graph_cache.py`: `_compute_cache_key` (37 lines).

Public GraphCache refusal behavior, callable compatibility surfaces and supported
runtime paths remain. In particular, the legacy VMU socket API was not removed:
its compatibility disposition is separate from proving a private helper uncalled.
The final KV parking probe remains; only its exploratory predecessors were retired.

Generated Python/pytest/ruff caches outside the artifact tree were removed:
1,286 files, 32,904,150 bytes.

## Removed files

Every following path has an exact external backup at `before/<path>`. The obsolete
root source-preview manifest described a different imported checkout; future
exports generate fresh manifests using `scripts/replay_source_packet.py`.

- `DJINN_APPLICATION_DEEP_RESEARCH_PROMPT_20260822.md`
- `DJINN_CONTINUATION_DEEP_RESEARCH_PROMPT_20260823.md`
- `DJINN_DOCUMENT_ANALYSIS_CODING_AGENT_PROMPT_20260905.md`
- `DJINN_EXTERNAL_REVIEW_PROMPT_20260907.md`
- `DJINN_EXTERNAL_WORKLOAD_EVIDENCE_AGENT_PROMPT_20260822.md`
- `docs/DJINN_EXTERNAL_CLAIM_REVIEW_PROMPT_20260922.md`
- `docs/verification_command.txt.bak`
- `SOURCE_PACKET_MANIFEST.json`
- `scripts/kv_park_probe.py`
- `scripts/kv_park_probe_phased.py`
- `docs/archive/REVIEW_BRIEF_ASPLOS.md`
- `docs/archive/ASPLOS_SESSION_STATUS.md`
- `docs/archive/ASPLOS_NEXT_SESSION.md`
- `docs/archive/KV_BRIDGE_HANDOFF.md`
- `docs/archive/HANG_ROOT_CAUSE.md`
- `docs/archive/H100_RUN_HANDOFF.md`
- `docs/archive/SESSION_HANDOFF_D.md`
- `docs/archive/20260914_transaction_consolidation/README.md`
- `docs/archive/20260914_transaction_consolidation/TRANSACTION_NSDI_PLAN_ORIGINAL.md`
- `docs/archive/20260914_transaction_consolidation/FEASIBILITY_PROMPT_ORIGINAL.md`
- `docs/archive/20260913_reconciliation/EXPERT_PANEL_REVIEW_20260913.md`
- `docs/archive/20260913_reconciliation/DJINN_STREAMING_DESIGN_ANALYSIS_20260913.md`
- `docs/archive/20260913_reconciliation/IMPLEMENTATION_PLAN_BEFORE_RECONCILIATION.md`
- `docs/archive/20260913_reconciliation/README.md`
- `docs/archive/20260913_reconciliation/START_ASPLOS_AGENT_BEFORE_RECONCILIATION.md`
- `docs/archive/20260913_reconciliation/MASTER_STATUS_HISTORY_THROUGH_20260913.md`

## Recovery

To restore a removed file, first verify its backup hash against `BEFORE.json`,
then copy only that file to its original relative path. Example, from the repo:

```bash
cp /home/anna_yoon/Djinn_repository_cleanup_20261003/before/scripts/kv_park_probe.py scripts/kv_park_probe.py
```

Do not copy the whole backup over a subsequently edited worktree. Existing Git
history also retains tracked versions, but not necessarily the latest uncommitted
bytes; use the external snapshot for exact pre-cleanup recovery. The backup is
local and is not included in a future source-only checkout.

## Validation

Validation completed using the pinned Python 3.11 environment with CUDA hidden:

- Eight affected runtime/package/source-export suites: **92 passed, 1 skipped**.
  All eight per-file JUnit reports completed with zero failures/errors. The
  combined runtime run also completed with the same result.
- The exact before/after CPU/document command: **150 passed, 1 skipped, 37 failed**
  in both runs. The 37 failing node IDs are identical; these are pre-existing
  historical evidence/citation gate failures. No historical assertion was weakened
  or failure skipped to make cleanup appear green.
- AST comparison against the backup confirms the four edited runtime modules
  differ only by removal of the four selected private helper definitions.
- Every removed file's backup matches its original SHA-256. New entry-document
  Markdown links resolve. The Git diff whitespace check passes.

Exact commands, logs, JUnit XML, failure-ID comparison and source-change hashes
are retained in the external backup directory. `CHANGES.json` describes this
cleanup relative to the user's original dirty tree, rather than attributing the
whole Git diff to this task. No GPU tests were needed for these non-executed helper
removals; no new GPU performance or correctness claim follows.

## 2026-10-30 consolidation

The user requested one improved plan and removal of reviews/stale documentation.
The live route is now [current status](DJINN_CURRENT_STATUS.md),
[the implementation plan](DJINN_IMPLEMENTATION_PLAN.md), deployment/API contracts
and REPRODUCING. The chronological status history was replaced by a current
summary; completed work is not an active queue.

Removed 99 obsolete root/docs documents and five superseded private
review/planning packets. The verified recovery copy is:

`/home/anna_yoon/Djinn_document_cleanup_20261030/`

- `before-repo/<original path>`: original repository documentation.
- `before-private/<packet name>`: original private planning/review packets.
- `BEFORE.json`, `SELECTION.json`, `REMOVALS.json`: hashes, exact selection and removals.
- Validation logs and final change records are stored there, outside the reading route.

Historical documents still required by citation/claim regressions, frozen ABI
records or experiment-source custody remain classified as evidence, never as
current instructions. Raw acquisitions, failed gates, paper drafts, model assets
and frozen source/qualification packets were not removed or rewritten. Required
current API/lifetime/temporary-budget/phase contracts remain. No runtime, test or
dependency code was changed. The preserved combined-process sanitizer failure
and slow-delivery timeout remain explicit in current status.

Validation: 137 checks passed. The same 37 historical-receipt failures reproduced
against the pre-cleanup documents in an isolated baseline view; there were no
new failure IDs. All 66 checked live-route links resolve. The 872 frozen
runtime/qualification inputs and 283 indexed empirical evidence files remain
unchanged. This documentation cleanup adds no GPU qualification.
