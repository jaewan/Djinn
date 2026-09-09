# S0 — baseline, evidence index and G0 proposal

Packet S0 of `DJINN_RESUBMISSION_MASTER_PLAN.md` §13. Inspection and
documentation only: no runtime, harness, environment, artifact or Git-history
edits were made. **This does not complete G0.** Twelve §7.2 cells remain, five
of which now have evidence-backed proposals and seven of which require the
project or scientific owner.

## 1. Baseline (Class R, executed)

| Item | Value |
|---|---|
| Repository | `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos` |
| HEAD | `29064c1b58467451d90ef14a292ab8d70d58d6a1` |
| Branch | `session/asplos-nnsight-defeater-20260818` |
| V4 sibling HEAD | `17a7b17dc26c6e27253c5849a79d90e4fcd29673` (matches the plan's recorded value; **23 files dirty** in that worktree) |
| Interpreter | `/home/anna_yoon/…/.venv-a40-py311/bin/python`, Python 3.11.0, executable |

**The plan's recorded baseline `31f4165` is seven commits stale.** HEAD adds
today's repairs: `136bc01`, `66639aa`, `675bd26`, `c83f5c6`, `d1b52a5`,
`7abe001`, `29064c1`. §0's "Inspected committed baseline" is a historical record
of what R2 read and should stay as it is; G0 selects its own baseline, and the
proposal below is HEAD.

### File ownership — do not adopt or discard

14 tracked files were already modified before this session and are **user-owned
active edits**, unrelated to today's repairs:

```
ASPLOS_C1_BOUNDARY_ARGUMENT.md          djinn/frontend/core/capability_manifest.py
ASPLOS_NEXT_SESSION.md                  docs/DOCUMENT_INDEX.json
ASPLOS_TABLE1_POSITIONING.md            docs/asplos/capability_manifest_v1.json
DJINN_DESIGN_AND_RESEARCH_PLAN.md       docs/asplos/figures/fig2_stack_cutpoints.svg
artifacts/asplos/kv_park_probe_positive.json   experiments/asplos_lazytensor_hlt1_results_v1_3.md
scripts/asplos_capability_manifest.py   experiments/asplos_osdi_salvage_inventory_v1.md
tests/test_capability_manifest.py       tests/test_claim_ledger_gate.py
```
plus one deletion, `docs/AZURE_H100_VALIDATION_PROMPT.md`. A G0 baseline must
name whether these are in or out; they are not part of any commit above.

## 2. Environment (inventoried, not changed)

| Component | Version |
|---|---|
| torch | 2.8.0+cu128 (CUDA 12.8, cuDNN 91002) |
| transformers | 4.44.2 |
| accelerate / safetensors / tokenizers | 1.14.0 / 0.8.0 / 0.19.1 |
| numpy / triton | 2.4.6 / 3.4.0 |
| pytest / pytest-asyncio | 9.1.1 / 1.4.0 |
| Device | NVIDIA A40, sm_86, 44.45 GiB total, 44.19 GiB free at inspection |
| Driver | 560.35.03 |
| Disk | 8.4 TB available |
| Ports 15990-15993 | all free |
| Other GPU processes | none |

## 3. Checkpoint identity (read from the cache, not inferred)

| Model | Resolved revision | Size | Bears on |
|---|---|---|---|
| `distilgpt2` | `2290a62682d06624634c1f46a6ad5be0f47f38aa` | 340M | **Confirms §7.2's integration fixture exactly** |
| `gpt2-xl` | `15ea56dee5df4983c59b2538573817e1667135e2` | 6.0G | Streaming fixture — §7.2 had this UNSET |
| `gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | 526M | Small-ring boundary cases |
| `facebook/opt-30b` | `ceea0a90ac0f6fae7c2c34bcb40477438c152546` | 56G | Historical capacity table is reproducible locally |
| `facebook/opt-66b` | `7259969061237fe940036d22bea0fd349e4485e9` | 125G | Scaling point |
| `TinyLlama-1.1B-Chat-v1.0` | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | 2.1G | Candidate GQA control |
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | — | Candidate modern-GQA control |

OPT-30B and OPT-66B being present locally is material: the plan treats the
historical OPT capacity tables as "a promising lead … reproduce with output
verification before using as a headline", and reproduction needs no download.

## 4. Baseline test state

Class C (§13.1, run verbatim during this packet): **31 tests executed and
passed**. Separately, the verifier **collects** the same 31 node ids and checks
the set, not merely the count. These are two claims: collection is not
execution, and the verifier only executes them when given `--run-tests`.

Full-suite state is deliberately **not** reported as a pass/fail number.
Per §8.7 the comparison unit is the per-file run; the suite currently reports 27
failures whose membership moves between runs at one commit. Two movers were
characterised today: `test_tensor_process_vertical_slice.py` rotates its failing
member and passes per-file, and
`test_storage_graph_lifecycle.py::test_automatic_heartbeat…` is a cold-start
timing flake (0.12 s lease against a 0.35 s sleep) that fails run 1 and passes
runs 2-6 identically with and without today's changes.

## 5. Evidence index (§8.6)

| Claim family | Record (sha256 head) | Raw artifacts | Disposition |
|---|---|---|---|
| Historical OPT capacity | `capacity_rebase/RESULTS_SUMMARY.md` `518e75438dfc` | not co-located | Lead only; §6 requires re-running with output verification before headline use. Checkpoints now confirmed present |
| Small-ring gpt2-xl correctness | `RESULTS_SLOT_LIFETIME_FIX_20260905.md` `ff70eab2306d`, `RESULTS_LOGIT_DELTA_20260905.md` `505bbd2d7705` | in-record tables | Supports bit-exactness in the tested 3-slot config; extended today by `tests/test_resubmission_ring_contract.py` |
| Session density | `expB_session_density/RESULTS_A40_SWEEP_20260905.md` `ce287f8f2360` | `results_sweep/` 5 JSON — **UNTRACKED** | Allocation/swap capacity only; §6's N=241 caveat stands |
| Co-tenancy | `RESULTS_COTENANCY_CONTROLLED_20260905.md` `a6d8b4644dcf` | `results_cotenancy/` 11 JSON — tracked | Settled: +3.5-4.2% vs sequential, mechanism is KV's 7.5% small-transfer shortfall. Supersedes E1/E1a |
| Corrections | `ERRATA_20260905.md` `653bb71cb88d` | — | E1b is the standing entry |
| Architecture review | `ARCHITECTURE_REVIEW_20260905.md` `08bd1f3efb63` | — | Advisory; its C2 repointing is a G0 decision, not a finding |
| Test isolation | `KNOWN_ISSUE_TEST_ISOLATION_20260905.md` `35f04d948b8a` | — | Root cause fixed (`c83f5c6`, `29064c1`); residual rotation open |
| Original reviews | `OSDI_Paper/reviews.txt` `736cf7e79a90` | — | **UNTRACKED**, not gitignored |
| V4 records | sibling worktree `17a7b17`, **23 files dirty** | — | Indexed only where cited. Hashes for the five cited records are in §5b; pin those hashes rather than the worktree, which is not clean |

### Finding: 19 raw artifacts exist only as untracked files

`results_sweep` (5), `results_concurrent` (6), `results_gqa` (2),
`results_temporal` (4), `results_vmu` (2) and `OSDI_Paper/reviews.txt` are
**not gitignored — simply never added**. Their prose records are committed,
which is exactly the case §8.4 calls out: "a prose record committed to Git is not
a backup of its raw JSON or tensors." A `git clean -fdx` would destroy the
density, GQA, temporal and VMU raw data behind four tracked records.

**The capture set is 31 files, not 19.** Alongside the 19 JSON there are 11
CSV files and `OSDI_Paper/reviews.txt`. An earlier draft counted only the JSON
and would have under-preserved the set by a third.

**Backup performed** (copy-only; originals neither moved nor deleted), to a
fresh directory outside every worktree:

```
/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/
  MANIFEST.json      path + size + sha256 for all 31 files, plus source commit
  payload/<original relative paths>
```

All 31 verified against the manifest after copying. `verify_s0_baseline.py
--manifest <path>` re-checks the originals against it.

**Still outstanding:** this is one disk. §8.4's intent is survival, and a second
directory on the same volume protects against `git clean`, not device failure.
Replication to independent storage needs a destination the owner names.

## 5b. Prior negatives, and which comparison each one binds

S0 is required to "identify which prior negatives bear on each comparison".
All copies below were compared by hash and are byte-identical across every
worktree that holds them, so content is pinnable by hash even though the
worktrees are not clean. The counts were produced by
`verify_s0_baseline.py`, which sweeps sibling directories rather than a
hand-written list -- an earlier hand count of 3 was low.

| Negative record | sha256 head | Where | Binds which comparison |
|---|---|---|---|
| `asplos_shared_session_defeater_results_v1.md` | `f7a11e575a4ce1c8` | **6** worktrees, byte-identical in all (`Djinn_v4_integrated_data_plane`, `Djinn_design_audit`, `Djinn_shared_session_vertical_slice`, `Djinn_asplos_agent_gate`, `Djinn_canonical_v3`, `Djinn_v4_7294e30_gpt2_a1_seal`) | The resident shared-worker control in S5. Historical evidence on abstraction cost in shared sessions; read before claiming C3 reuse is cheap |
| `asplos_post_hlt1_osdi_mechanism_audit_v1.md` | `9f58b58617e5b3e9` | **5** worktrees, byte-identical in all; the `Djinn_asplos` copy is **UNTRACKED** | Which OSDI mechanisms were unsupported. Bounds what the incumbent comparison may assume Djinn already does |
| `asplos_nnsight_substitution_protocol_v1.md` | tracked, `experiments/` | `Djinn_asplos` | The activation/intervention comparator. §4.2 requires inspecting the existing NNsight/substitution negatives **before** interpreting new results |
| `asplos_osdi_salvage_inventory_v1.md` | `f15f32a15198` | `Djinn_asplos` (tracked, and **user-modified** — see §1) | Records the NO_DEFENSIBLE_ASPLOS_CORE decision; bears on whether any historical result may be reused as a headline |
| V4 `a1_dense_window_record_v1.md` | `042934475c55` | sibling `17a7b17` | The matched-performance negative. §6: do not transfer it to all model scales, and do not treat optimization diagnostics as replacing the frozen run |
| V4 `terminal_frontier_qualification_record_v1.md` | `ae4556c272b3` | sibling | Event/publication lifetime only, in its qualified configuration |
| V4 `a1_sae_training_gpu_record_v1.md` | `5b8004f613a0` | sibling | Not evidence of useful multi-tenant training |
| V4 `a1_cpu_v4_reconnect_record_v1.md` | `36a678c55230` | sibling | Loopback reconnect only; does **not** establish released HBM on reconnect |
| V4 `a1_sam2_working_set_audit_v1.md` | `9e9d0f1a16b0` | sibling | Application-admission limits; not a successful SAM2 deployment |

**Correction made during this packet.** An earlier pass recorded the
shared-session defeater as MISSING. That was wrong: it was searched for only in
`Djinn_asplos`, while §6 states the V4 evidence "remains in the sibling
repository". It is present in six worktrees and byte-identical in all of
them. An earlier line in this record said "three"; that was a hand count, and
the swept count is six.

## 5c. Repository topology (bears on file ownership)

The checkout is one repository with **21 additional git worktrees** plus two
unrelated repos (`ndif-src`, `pytorch-tutorials`) and `clusterdata-gentd26`.
Several worktrees are dirty: `Djinn_v4_integrated_data_plane` (23),
`Djinn_canonical_v3`, `Djinn_external_workload_evidence`,
`Djinn_osdi_replay_integrated_ce925cf`, `Djinn_production_wiring` (1 each).
Because they share one object store, a G0 baseline must name the **worktree** as
well as the commit, and §0's "establish who owns the ongoing change" applies
across all of them, not just this directory.

One temporary worktree created during today's regression comparison (at
`2daf3c4`, in scratch) was removed and pruned during this packet; the 21
pre-existing worktrees were not touched.

## 6. G0 proposal (§7.2)

**Evidence-backed proposals — owner ratifies:**

| Cell | Proposal |
|---|---|
| Source baseline | HEAD `29064c1`; explicitly include or exclude the 14 user-owned files in §1 |
| Environment | The §2 table, recorded not upgraded |
| Integration fixture | `distilgpt2` @ `2290a626…` — confirmed present and matching |
| Streaming fixture | `gpt2-xl` @ `15ea56de…`; ring bytes still owner-set |
| Resources | Whole-process A40 (44.45 GiB), 8.4 TB disk, ports 15990-15993 reserved, one campaign at a time |

**Owner recommendations were recorded in §7.2 on 2026-09-05** and supersede the
list this section originally carried. Decided in full: C2 route (performance
retained), load shape (closed-loop plus a synchronized-return burst), comparison
set (resident control + interruption-aware incumbent + equal-information
specialist, with **quantization assessed separately rather than as a comparator
arm**), and request granularity (fixed-length greedy visits over the existing
completed-response RPC).

**Still open, and not resolvable from this inspection:**

1. **The application's service requirement** — the numeric response objective,
   `delta_min` and `tau_max`. The owner's condition is that these need an
   application requirement or an explicitly chosen engineering target.
2. **Who owns the work** — implementation owner, measurement owner, independent
   gate reviewer, and a stop date. A verifier is not the reviewer.
3. **Which real KV workflow** carries session capacity. Checkpoint availability
   is explicitly not workload justification, so nothing in §3 of this record
   supplies it.

An earlier draft of this section argued the ~2x serialization term should inform
`tau_max`, and called the C2 route "the single highest-leverage decision" partly
on that basis. That argument is withdrawn: the term is an idealized upper bound,
not a measured penalty (§5.1).

## 7. Packet scopes and artifact root

- **Fresh artifact root:** `artifacts/resubmission/<UTC>-<source>-<packet>/`,
  created with `exist_ok=False`. Verified absent today; no existing evidence
  directory is reused or cleaned.
- **S1** (endpoint contract) depends on "S0 **and G0 approval**" (§13). S0 does
  not unblock it and confers no implementation authority. An earlier draft of
  this record called S1 unblocked; that was wrong.
- **S2** (ring correctness): work already done under separate authorization
  stands — the zero-slot refusal, `[2,5,8] -> [0,1,2]` mapping and lookahead
  refusal cases exist and pass. Remaining scope (pass boundaries, A→B→A
  switching, tied weights) is new work and is **not** authorized by S0.
- **S3, S4, S5, S6** remain blocked on G0.
- **Class C pinned node ids (31):** `tests/test_gpu_reservation.py` (4),
  `tests/test_gpu_serialization.py` (3),
  `tests/test_asplos_m0_activation_hooks.py` (21),
  `tests/test_asplos_m0_persistent_parking.py` (3).

## 7b. Verifying this record

`OSDI_Evaluation/verify_s0_baseline.py` re-derives every pinned fact above from
the live system and exits non-zero on drift, so a later packet cannot build on a
stale baseline. It writes nothing. Each expectation is also checked for presence
in this document, so editing one without the other fails.

It separates two kinds of fact that the first version conflated:

- **Frozen baseline** — what S0 inspected. Checked for continued availability
  and identity: the inspected commit `29064c1` is still an ancestor of HEAD, the
  checkpoints still resolve *and their snapshots materialise*, the cited records
  still hash as recorded, the capture set is intact by extension. These are
  historical observations and are never edited to make the checker green.
- **Current readiness** — port availability, whether a named `--run-dir` is
  fresh, whether Class C actually passes (`--run-tests`). These change
  legitimately when a campaign runs.

The first version failed both ways: it asserted the *current* HEAD appeared in
this document, which stopped being true the moment S0 was committed (it read
35/36 one commit later), and it required `artifacts/resubmission/` to stay
absent, which the first authorized campaign would break.

Current state: **55/55** frozen+readiness checks hold; **56/56** with
`--run-tests --manifest --run-dir`.

**Coverage, stated honestly.** This is a drift detector, not a proof of a clean
baseline. It does not establish that every snapshot file of a checkpoint is
loadable, that the Class C tests pass unless `--run-tests` is given, or the
contents of the untracked artifacts beyond their inventory and manifest hashes.
Mutation testing establishes discrimination for the classes tested, not
completeness of the verifier. An earlier draft of this section claimed every
expectation was also checked for presence in this document; only 2 of 7 groups
did so. All pinned values are now checked, and the claim matches the code.

## 8. Acceptance

S0's acceptance is the owner approving G0 or explicitly listing unresolved
cells. Seven cells above cannot be filled without the owner, and per §7.2 a
scientific blank may not be closed with a reasonable default. **G0 is
incomplete; runtime work beyond S1/S2 stays blocked.**
