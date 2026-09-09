# Commit handoff — 2026-09-06 (PREPARED, NOT EXECUTED)

Nothing is staged and nothing is committed. HEAD remains
`3d4e6b7fb740779758253cd46df1bd323e3ab11d`. This document lists scope for
approval. No blanket staging.

Two workstreams edited this tree today; a third set of edits pre-dates both.

## A. PRE-EXISTING owner edits — EXCLUDE from every commit below

Present in `git status` at session start, untouched by either workstream:

    ASPLOS_C1_BOUNDARY_ARGUMENT.md              ASPLOS_NEXT_SESSION.md
    ASPLOS_TABLE1_POSITIONING.md                DJINN_DESIGN_AND_RESEARCH_PLAN.md
    DJINN_RESUBMISSION_MASTER_PLAN.md           artifacts/asplos/kv_park_probe_positive.json
    djinn/frontend/core/capability_manifest.py  (34+/8-)
    docs/AZURE_H100_VALIDATION_PROMPT.md (deleted)
    docs/DOCUMENT_INDEX.json                    docs/asplos/capability_manifest_v1.json
    docs/asplos/figures/fig2_stack_cutpoints.svg
    experiments/asplos_lazytensor_hlt1_results_v1_3.md
    experiments/asplos_osdi_salvage_inventory_v1.md
    scripts/asplos_capability_manifest.py
    tests/test_capability_manifest.py (36+/0-)   tests/test_claim_ledger_gate.py (28+/1-)

Plus the untracked memo/prompt documents and `OSDI_Paper/` from session start.

## Commit 1 — runtime mechanism repairs (base)

Rationale: these repair a mechanism that reported itself active while doing
nothing. Commit 2 depends on the resident bind existing.

| file | hunks | owner |
|---|---|---|
| `djinn/server/ring_buffer_model_cache.py` | +9: sets `model._djinn_ring_streaming = hook_manager` | this session |
| `djinn/server/hybrid_executor.py` | +21: `_ensure_model_on_gpu` skips parameter placement for ring-streamed models, places buffers only | this session |
| `djinn/backend/runtime/weight_hooks.py` | `_bind_resident_params()` and its call BEFORE the fits-resident early return | this session |
| `djinn/server/model_cache_v23.py` | honours `ring_buffer_capacity_gb`/`GENIE_VMU_RING_BUFFER_GB` clamped to Text budget; streaming-decision log reports the threshold actually applied | this session |

Required tests in the SAME commit:

    tests/test_ring_streamed_model_not_moved_to_device.py   (3, mutation-checked)
    tests/test_ring_resident_params_bound.py                (5, value/alias oracle,
                                                             incl. all-resident path)

**`weight_hooks.py` is shared with commit 2.** If the two commits cannot be
separated cleanly by hunk, commits 1 and 2 must be squashed rather than split —
see the ordering constraint below.

## Commit 2 — ring layout policy and tied mixed-residency repair

| file | hunks | owner |
|---|---|---|
| `djinn/backend/runtime/ring_buffer.py` | +88: `streaming_slots`, `slot_sizing`, `streaming_layout`, tied-weight registry hooks | other session |
| `djinn/backend/runtime/weight_registry.py` | +5: `tied_weights` | other session |
| `djinn/backend/runtime/weight_hooks.py` | `_resident_alias_rebinds`, per-block alias restore, late-norm pass-reset fix | other session |

Required tests in the SAME commit:

    tests/test_ring_tied_mixed_residency.py
    tests/test_ring_layout_policy.py
    tests/test_ring_actual_forward_boundary.py

**Ordering constraint (must not be violated):** the layout optimization must not
land in any commit that lacks the tied-weight alias repair. Streaming a tied
output weight corrupts the resident embedding's binding on the next forward, and
the two-slot/exact layout increases streamed-alias exposure. No intermediate
commit may contain the layout change without the alias repair.

## Commit 3 — model identity

| file | hunks | owner |
|---|---|---|
| `djinn/core/fingerprint_policy.py` | +33: `_get_hf_revision` prefers ghost metadata, then `config._commit_hash`, then hub, then `main` | this session |

Required test: `tests/test_fingerprint_revision_pinning.py` (4).

Independent of commits 1-2; may land in any order relative to them. Repairs a
§7.2 load-bearing property that was false offline.

## Commit 4 — evaluation harnesses (no runtime path)

    OSDI_Evaluation/capacity_rebase/djinn_public_arm.py        (new)
    OSDI_Evaluation/capacity_rebase/output_oracle.py           (new)
    OSDI_Evaluation/capacity_rebase/test_output_oracle.py      (new, 9)
    OSDI_Evaluation/capacity_rebase/test_measurement_protocol.py (new, 6)
    OSDI_Evaluation/capacity_rebase/measurement_protocol.py    (modified)
    OSDI_Evaluation/capacity_rebase/hf_capacity.py             (modified)
    OSDI_Evaluation/capacity_rebase/flexgen_capacity.py        (modified: package detection)

`djinn_capacity.py` is deliberately NOT modified; it is frozen evidence.

## Commit 5 — records and preserved artifacts

    OSDI_Evaluation/capacity_rebase/REPAIR_STATUS_20260906.md
    OSDI_Evaluation/capacity_rebase/REPRODUCTION_SCOPE_20260906.md
    OSDI_Evaluation/capacity_rebase/RING_LAYOUT_PILOT_20260906.md      (other session)
    OSDI_Evaluation/capacity_rebase/RING_LAYOUT_RESULTS_20260906.md    (other session)
    OSDI_Evaluation/capacity_rebase/COMMIT_HANDOFF_20260906.md         (this file)
    OSDI_Evaluation/capacity_rebase/oracle_runs/                       (opt125m, opt30b)
    OSDI_Evaluation/capacity_rebase/run_logs/                          (worker/client logs)
    OSDI_Evaluation/capacity_rebase/results/                           (flexgen json)
    OSDI_Evaluation/capacity_rebase/artifacts/suite_attribution_20260906/
    artifacts/resubmission/ring_layout_20260906/                       (other session)

Failed, interrupted and excluded captures are retained deliberately, including
`exact2_r1` (failed the generated-sequence oracle; alias-bug evidence).

## Verification standing at handoff

- Focused qualification passed: 136 (other session) + ring/layout/tied/generation/
  EOS/fingerprint/oracle suites in this session.
- Full repository suite: 25 failed / 1986 passed on this tree; 24 of those 25
  reproduce at clean HEAD. One dirty-only failure is **attribution-unresolved**
  (`artifacts/suite_attribution_20260906/FINDING.md`).
- No claim of "verified no regression" is made from suite counts. Section 8.7
  makes per-file the comparison unit.

## Not included, deliberately

- No repair of Tensor Process machinery.
- No commit of GPU timing results as established performance findings.
