# First H100 response optimization milestone

User authorization: create a new branch, implement the optimization and test it.
Selected scope follows the completed design review: disabled receipt guards and
bounded outer framing only. Keep serializers, owning decoder, baseline algorithms,
state isolation, numerical tolerances, full output endpoint and legacy receipts.
No source changes to the historical profiling or original scientific readers.

Original runtime: b1a408892643f2f86ca2f9c1b260a1c9588b4c26, isolated worktree
`/mnt/djinn-replay/worktrees/response-original`, branch
`h100-response-original-control`. Candidate: `h100-response-optimization`.
Commit and freeze the same new diagnostic package in both worktrees; record exact
runtime/source differences before any GPU acquisition. These are local topic
branches, not publication or integration-branch updates.

CPU preparation:

- Focused receipt and framing tests: exact bytes, enabled/disabled accounting,
  independent existing decoding, bounded writes, watermarks, total timeout,
  disconnect, cancellation and no second response after transmission starts.
- Explicit variant-aware observer tests: original hash/combined write versus no
  disabled hash and bounded chunks. Strict source/qualification equality remains.
- Full 250 MiB CPU component probe: original, digest-only, combined; one warmup and
  one observation each, serialized after other preparation jobs finish. This
  component uses controlled response production, not actual model execution.
- Documented focused checkout tests, smoke-checkout, no full suite.

Fixed production framing policy: large responses retain the existing immutable
serialized bytes; initial drain, nine-byte header write/drain, 1 MiB body-view
chunks each followed by drain, final drain after restoring old watermarks.
High/low watermarks 1 MiB/256 KiB, observed queue cap 2 MiB+9 bytes, total send
deadline 60 seconds. No new tensor borrowing or output pool. Small response path
and legacy one-request connection policy remain. The existing GPU resource guard
and 900-second acquisition deadline remain mandatory.

Prospective GPU order, exactly eight acquisitions if all previous gates pass:

1. Original five-cut Djinn timing qualification, existing mode=qualify.
2. Candidate five-cut Djinn timing qualification, existing mode=qualify.
3. Original light diagnostic: cut10 warmup then cases1/39.
4. Candidate light diagnostic: cut10 warmup then cases1/39.
5. Uninstrumented original block A1.
6. Uninstrumented candidate block B1.
7. Uninstrumented candidate block B2.
8. Uninstrumented original block A2.

Each uninstrumented block uses the existing mode=pilot with cut10 warmup and all
five cuts1/10/20/30/39. AB/BA is a bounded change-control test, not a publication
campaign or a new three-arm win. Exactly two observations per variant/cut; no
statistical equivalence claim. No heavy CUDA repeats: this milestone changes
response handling, and device execution is already profiled separately.

Use unchanged H100 native references and deterministic2048 inputs from
`/mnt/djinn-replay/runs/h100_first_v2/allcuts_native`; preserve pinned checkpoint
revision5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1 and runtime dependency pins.
Revalidate full sealed reference identity and matching inputs/configuration.
Qualification observes five complete outputs and physical lifecycle per cut,
plus positive/negative owner/backing controls. Independent reduction precedes
each next launch. All outputs remain complete [1,2048,32000] FP32 owning CPU
tensors, held through close. No projection, dtype change or output memoization.

GPU arms serialize under UUID-bound exclusive run_guarded.py; no downloads,
bulk hashing or unrelated CPU work during episodes. Source/checkpoint validation
and audits remain outside timed intervals. Stop on failed scientific/resource
gate; preserve every failed capture. A demonstrated measurement or implementation
defect can be repaired with focused tests and a fresh source-qualified capture,
but never relax numerical, ownership or exclusion requirements.

Expected evidence: 30 full tensors per qualification, 15 per diagnostic, 30 per
uninstrumented block; 210 full tensors total, 55,050,240,000 payload bytes.
Existing per-role32 GiB evidence and worker/client64/4 GiB host budgets apply.
No retained/recompute baseline change in this milestone; no post-change ratio
against their old pageable builds will be advertised as an optimized frontier.

Report exact commits, runtime diff, tests, independent gate counts, commands,
hardware, component and end-to-end costs, all resource observations, failures and
artifact manifests. Stop after the selected milestone; later decoder/pinned-
baseline/segmented-receiver proposals require their own bounded work decision.
