# R9-AF: actual-model role integration and small shared-GPU qualification

The owner requests proceeding and assigning jobs to `na1`. This extends the
completed CPU preparation with actual-role implementation and bounded functional
GPU qualification. It does not authorize model downloads, package downloads,
changes to peers' environments, cloud purchases, runtime edits or manuscript
changes. **Dated owner update:** the owner subsequently authorized downloading
the selected13B checkpoint using the project HuggingFace credential. Main alone
handles that credential; never copy it to na1, source snapshots or logs. The
selected current-build revision is `5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`.
The original submitted revision remains unknown. This supersedes the no-model-
download restriction for this one selected snapshot, not package/cloud scope.
Copying our already installed dependencies into a new owned na1 scratch
directory is an implementation step; pin/record versions and provenance, do not
install over existing environments. Timings on na1 are never comparative evidence.

Main owns protocol/support/launcher/integration/docs. Native implementer owns
`native.py` and `test_native.py`; public implementer owns `public.py` and
`test_public.py`; independent reducer/na1 implementer owns `reduce.py` and
`test_reduce.py` plus its own new remote scratch. No edits to the frozen CPU
package or runtime. Main captures source and inputs, schedules GPUs and merges.

At selection, actual13B checkpoint and input materialization were missing.
The authorized download and independent full-payload/header/input preparation
have now completed in `20260909_r9af_download_13b_v1` and
`20260909_r9af_actual_scope_v1`. This is still not GPU qualification. The roles
must be executable with those prerequisites, but their initial
qualification uses a separately declared locally generated random40-layer Llama,
width32/vocabulary128/128 input tokens, FP16/eager/no-grad/no-KV. It is not13B or
application-quality evidence. One cut10 first, then all five prospective cuts;
exact full FP32 outputs versus independent same-backend native repetitions.
Do not change tolerance or select another fixture after seeing results.

The full matrix uses native5 + retained5 + public5 outputs per cut (75 total).
Native references use independent full recomputation; the capable retained
implementation must not import Djinn and inherit its frontend wrappers. It may
retain pinned immutable host state and borrow immutable context. Public execution
uses the real normal APIs; a separate trusted observer observes only and may
remove one disposable owned negative-control backing. All direct execution
remains off the diagnostic channel.

Outputs are complete CPU tensors, with stage and evidence clocks distinct.
Observe actual full/suffix/norm/head visits, model configuration and local
checkpoint bytes, Text-backed non-ring placement, current/host state contents,
pinning, physical reclamation, restoration and owner cleanup. Independently
derive tensor geometry from the observed model/scope, not the tiny CPU reducer.
Failure captures remain; no retry-until-green or ACK-only qualification.

Small jobs have a4-GiB observed own-allocation limit,4-GiB driver headroom,
128-MiB Text, Data/Stack ceilings1GiB/512MiB,64-MiB host state,8-GiB worker and
2-GiB client RSS limits. These are gates, not OS-enforced reservations. Shared
guard monitors peers and only terminates its own process tree if our budgets or
headroom fail. Use bounded deadlines and fresh ports. No peer kill/reset. Both
performance arms remain on the idle local A40 under the unchanged strict guard.

Main freezes source/checkpoint manifests before running; full focused CPU tests
and targeted mutations precede GPU use. The independent reducer accepts only
what actually ran and labels the single-cut gate separately from five cuts and
actual13B. No full-repository or publication repetitions are needed at this stage.

## Dated qualification correction — first na1 acquisition

The native small cut10 acquisition completed. The first public acquisition
saved its five outputs and refusal controls but failed the original driver
predicate requiring complete absence from `SessionManager.sessions`. Keep that
failed capture unchanged. Independent full-output reduction of the same native
and public captures passes the numerical checks; this does not change its
original driver outcome.

The predicate incorrectly classified a deliberately retained `CLEANED` lease
as a live session. `SessionManager.kill_session` clears refs and reference
counts before committing `CLEANED`; `create_session` preserves the old epoch
when reusing the identifier. Do not delete this metadata to make a check pass.
The corrected qualification requires no live owned tensor/session resources:
no arena, store members, continuation records or observed tensor references,
and each remaining known owner/foreign-control lease must be `CLEANED`, have
empty refs/reference counts and no cleanup in progress. Record its epoch and
raw dictionary presence. Reject unknown owners and ACTIVE/DEAD leases. The
claim is resource cleanup with inert metadata retained, not an empty registry
or bounded metadata over an unbounded stream of unique users.

Add a CPU control using the real SessionManager and rerun one public small
capture under the corrected observer after qualification. Inputs, model,
precision, complete-output comparison, physical-reclamation obligations and
resource bounds are unchanged. This is a measurement-contract correction,
not a runtime repair or numerical-tolerance relaxation. Separately fix the
reader's assumption that native files have public-only per-file metadata;
both arms must be checked against their independently sealed bytes, and public
metadata must additionally agree. Preserve the original and corrected readers.

## Dated closure — 2026-09-09

This functional work order is complete: final CPU79 primary tests plus96
subtests; small shared-GPU five-cut136/136; actual13B local five-cut136/136 with
all75 full outputs, physical backing/lifetimes and clean guards. The failed
first public capture remains preserved. No runtime file changed in this packet.
See [the execution record](../RESULTS_R9AF_20260909.md) and master§14.49 for
exact identities, limitations, custody and the next common-endpoint timing
bridge. These qualified functional acquisitions are not a latency comparison.
