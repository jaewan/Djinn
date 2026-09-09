# R9-AF — selected13B materialization and functional qualification

Status: **actual13B five-cut functional qualification passes136/136**. Small
shared-GPU five-cut qualification also passes136/136. Comparative timing is not
qualified. No runtime edits, package upgrade or commit in this packet.
The original submitted checkpoint revision and input remain unknown; this is
current-build revalidation of the retained white-box evaluation family.

## Materialization and input preparation

The owner authorized one download using the project HuggingFace credential.
`meta-llama/Llama-2-13b-hf` revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1` downloaded through its safetensors
route: ten files,26,034,162,834B,236.076s. No duplicate bin weights were downloaded.
The credential stayed local and was not transferred to na1 or captured.

`20260909_r9af_actual_scope_v1` independently hashes the full weight files,
checks safetensors headers/index/config/tokenizer and constructs the exact
recipient/donor2048-ID vectors. All363 FP16 parameters total26,031,728,640B
(24.244GiB);40 historical FP32 rotary buffers are explicitly accounted for.
Each full output is `[1,2048,32000]` FP32,262,144,000B. The fixed repeated-text
fixture is a mechanism test, not original-cloud-input or application-quality
evidence. Independent review reconstructed the IDs and parameter geometry.
The actual scope fingerprint is
`c7f37a3a4c320a27d036fe208102cfc1fba6bccd9e5f4a3f42a90c647d5bf875`.

## Initial integrated CPU gate

`20260909_r9af_cpu_v1` passes77 primary tests plus77 separately counted
subtests, across six fresh per-file processes; zero failures/skips. Source
boundary and complete seal independently verify. This covers the initial
acquisition/reducer/guard implementation, not GPU behavior. In particular,
its modeled public cleanup test missed the real tombstone semantics below.

## na1 functional qualification

The shared A40 uses an isolated byte-verified copy of the existing local
Torch2.8.0+cu128/Transformers4.44.2 package environment. Python is3.11.13 there
versus3.11.0 locally. No peer environment was changed. Small-model source
transfer verifies468 files including287 runtime files. Native/public use the
same relocated checkpoint and scope
`88f16542e03ce0d6ad65f40aff16a409892cb8b0aacefc26e520b7ce939f6ef3`.
Own GPU cap and independent free-headroom floor are4GiB each, sampled rather
than reserved. These shared runs are not performance comparisons.

The native cut10 acquisition completes with ten complete saved outputs.
47,168B of private state are observed in pinned host memory and restored;
the allocator-live drop is47,616B, separately reported rather than equated.
All observed owned state/output/model references are released. The guard
records no remaining owned GPU/process-group member and unchanged peer jobs
at its initial/final census. A preceding malformed module name was rejected
before process launch and is separately recorded, not counted as a GPU run.

The first public acquisition saves all five complete outputs and three typed
no-generation refusal controls but fails its cleanup predicate. Independent
raw reduction passes28/31 checks, including all exact native repetitions and
retained/public full-output comparisons. The three failures are the public
completion/row-completion/absent-lease obligations, all linked to that predicate.
The failed capture is preserved as failed; no performance claim follows.

Source inspection confirms that `SessionManager` deliberately retains inert
`CLEANED` leases to preserve the epoch fence across identifier reuse. Observed
tensor backing, arena and continuation entries were absent. The bounded
follow-up records full lease metadata and requires no live owned resources,
not deletion of useful epoch metadata. A real-SessionManager CPU control and
one fresh public acquisition have now passed. The original predicate and failed
capture stay available; numerical and physical-lifetime criteria do not change.

The independent reader also incorrectly expected native outputs to carry
public-only `file_bytes`/`sha256` metadata. Both captures already seal every
file's size/hash. The corrected reader requires those sealed bytes for
both roles and additionally compares the public metadata. A reader-only fix
does not require a new native acquisition; its source identity must be recorded
separately from the original collector.

### Corrected gates and complete small matrix

`20260909_r9af_cpu_v2` passes79 primary tests plus96 separately counted subtests
across six fresh processes, with zero failures/skips. This includes21 shared-
guard tests,14 native tests,18 protocol tests,8 public tests plus24 subtests,
13 independent-reader tests plus72 mutation subtests, and5 launcher tests.
It tests the actual SessionManager cleanup/reincarnation semantics rather than
requiring a mock dictionary deletion. The shared guard binds the exact
interpreter/role/scope/output/approval invocation, monitors bounded resources,
and cleans up only its owned process group, including surviving descendants.

The corrected small cut10 pair passes32/32 independent checks, with all15 full
FP32 outputs exact. Four saved-data mutations fail after the original positive
passes; the originals remain unchanged. The full small matrix at cuts
1/10/20/30/39 passes136/136, with all75 full outputs exact and six saved-data
mutations detected. All five cuts use the same fixed fixture, not five distinct
applications. The intervention maximum absolute logit change is0.1697998046875;
native repetitions have zero difference.

Both arms physically park47,168B per small cut. The capable native worker
retains its authoritative pinned host image after restore; Djinn drops that
host image after restoring current device backing. This is an observed policy
difference, not a comparative memory or speed claim. After the public matrix,
no live sessions, owned state backing, arenas or observed tensor references
remain; ten inert cleaned owner/control lease records remain explicitly
visible. Do not claim an empty registry or bounded metadata over unbounded users.

All na1 GPU jobs are finished. Initial/final peer censuses and owned-group
cleanup qualify; no peer job was signalled or reconfigured. The isolated copied
dependencies were byte-checked, but the original full dependency-verification
stdout was not saved as an artifact; custody records this limitation rather
than fabricating a receipt. Per-capture executed-source copies and seals exist.
The native one-cut collector predates the public/reader measurement corrections;
that mixed source identity is explicit, not represented as one timed build.

Sealed local copies of the remote evidence:

- `artifacts/resubmission/20260909_r9af_na1_initial_v1/`: native and failed public
  captures,1046-file outer seal
  `4192b19d3df0a67b198b7806c8892704438ffd1e7e98c9446183b56ef4dd4bdb`.
- `artifacts/resubmission/20260909_r9af_na1_corrected_v2/`: corrected public and
  independent cut10 reduction,1031-file outer seal
  `b7ac443f85444b72eec0a3081accb9687f8f4359c6c69b6f97d6b9d0f6581d28`.
- `artifacts/resubmission/20260909_r9af_na1_allcuts_v1/`: full native/public matrix,
  independent reduction and mutation evidence,1684-file outer seal
  `6af53a7a867be2b22a3c6cd5f625f0a5777855dfdc0d0ac28d5687c5008aee91`.

## Actual13B local qualification

The prospective resident configuration uses existing VMU knobs:26-GiB Text,
Data/Stack ceilings3/2GiB,38-GiB observed own CUDA limit,4-GiB driver headroom,
64-GiB worker/4-GiB client RSS limits,512-MiB host state and32-GiB evidence
limit per role. The finite ring threshold is2.0 because registration tests
free memory after allocating Text. Zero configured ring bytes alone would
not disable automatic ring selection. The reducer checks actual Text-backed
parameter views and absence of ring registration, not only intended settings.
These are observed gates, not OS-enforced reservations or a general placement fix.

`20260909_r9af_native13b_cut10_v1` and
`20260909_r9af_public13b_cut10_v1` complete on the idle local A40 under the
unchanged strict guard. Independent saved-output audit
`20260909_r9af_actual_cut10_audit_v1` passes32/32. All15 complete
`[1,2048,32000]` FP32 outputs satisfy the prospective exact policy. Native
repetition difference is0; the donor intervention changes logits by up to
18.09765625. No tolerance change or alternate input selection followed results.

Both arms physically park30,451,712B of private state. Djinn's observed state
device bytes fall from30,451,712 to0 while the pinned host image holds those
bytes; contents survive restore/intervention and the identity-after-patch
output remains exact. Its21 observed owned tensor references are dead after
close, with no persistent-store members or live sessions. Two inert cleaned
lease records remain. Native independently releases all363 parameter references,
model reference and owned state/output references. The processes exit and both
strict guards record an empty final GPU census.

The one-cut guard totals218.449s native and306.262s public are **not inference
latencies or a baseline ratio**. A read-only source/clock audit finds eight and
ten full-checkpoint hash scans respectively, because nested scope validation
repeats both inventory hashing and payload preparation. The native cut row
contains9.215s output production,1.282s CPU materialization and14.721s evidence
writes; public contains18.230s complete-wire responses and10.401s evidence
writes. Its4.562s worker execution is inside, not additional to, those wire
spans. These roles have different numbers of diagnostic/reference forwards and
are not a timing comparison. Keep the current qualification sources frozen;
remove redundant verification only in a separately tested future runner, with
mandatory pre/post content identity checks preserved.

### Five-cut gate complete

The sealed all-five scope in `20260909_r9af_actual_allcuts_scope_v1` changes only
selected cuts and expected output count from the accepted cut10 scope. Its
fingerprint is
`31c17842fc0eafb90660c245c5b2548673ef562a9c6353c15360d66cdf1bfcde`.
The two sequential acquisitions and their independent full-tensor audit pass:

| Capture | Result |
|---|---|
| `20260909_r9af_native13b_allcuts_v1` |50 full outputs; acquisition/source/checkpoint/resource closure passes; strict guard exits0 with no final GPU context |
| `20260909_r9af_public13b_allcuts_v1` |25 full outputs and15 typed no-generation controls; worker/client exit0; strict guard exits0 with no final GPU context |
| `20260909_r9af_actual_allcuts_audit_v1` |136/136 independent checks; all75 full outputs exact; `actual_model_qualified=true`, `performance_comparison=false` |

Native/public manifest hashes are respectively
`b49f8e0759508fab8c67231b094cc0d8ed0e49dad517f93419b8e19d9e1bfd74` and
`a5aec927de35c19306fa5d365be1c350a49c67156062e9f27636235030ca69c3`.
The independent reader hash is
`a18219b324b262ea4504e7c611d125e02f4e725c354e05838f59caaf3e367e4c`.
Each full output is250MiB;75 payloads total19,660,800,000B before containers
and observations. The two acquisition captures are13,118,351,712 and
6,766,451,257B before their manifests, each below the declared32-GiB limit.

At every cut, native repeats are exact, the intervention maximum absolute
change is18.09765625, and both arms physically park30,451,712B. The last cut
executes decoder block39, final norm and head, not a transfer-only endpoint.
All observed public tensor references are retired and the store is empty at
the end; ten known inert cleaned leases remain. The same-prefix/final-token
fixture explains the equal intervention effect across cuts; it is not five
independent scientific tasks. Both native and public streams are quiescent at
process exit. Do not present a reset-sensitive final CUDA peak counter as a
campaign-wide maximum; bounded resource observations and strict guard evidence
are retained at their actual boundaries.

The `20260909_r9af_runtime_boundary_v1.json` comparison confirms all287 runtime
Python files still equal the R9-AE snapshot and the actual R9-AF executed
sources. Current HEAD alone is not source identity; the actual copied sources
and source-boundary records identify each dirty build.

## Next gate and claim boundary

The functional matrix is complete. The next scientific step is a bounded
**common CPU-client endpoint** timing pilot against a capable
retained-state service and a separately labeled full-recompute control. Charge
initial full capture, park, restore, suffix, delivery, close and whole episode.
The reference's instrumentation/clones are not necessary stateless baseline work.

Minimum remaining glue: a thin standalone service around the qualified
`native.RetainedLlama`, a timing-specific normal Djinn client/worker wrapper
without qualification-only per-request inspections/writes, and a prospective
shared clock/endpoint reducer. Reuse the complete qualified outputs as oracles.
Permit legal baseline context reconstruction and alias reuse; do not require
the baseline to mimic unused Djinn bookkeeping. The existing NNsight adapter
is not a qualified Llama service, and resident13B does not require Accelerate
offloading. Require equivalent socket-delivered complete CPU outputs if that
is the selected service contract; a same-host shared-memory comparison is a
different transport scope, not an intrinsically invalid optimization.

One episode's five CPU outputs total1.22GiB. Moving their evidence writes until
after close is a candidate for clean episode measurement, conditional on the
unchanged4-GiB observed client cap including serialization transients. If it
does not fit, retain the actually instrumented wall and separate request sums;
do not subtract gaps and call the result an observed clean episode. Likewise,
removing repeated checksum scans cannot be credited as a runtime speedup.
First restore cost belongs with the first resumed result; later resident reuse
is not repeated parked reuse. A bundled known-program claim must survive legal
baseline bundling or remain explicitly a stepwise client-driven comparison.

This packet is current-build A40 functional revalidation of one original
evaluation family. It is not H100 timing reproduction, recovered historical
input/revision, application quality, general transparency, a stronger comparative
C2/C3 result, or an automatic submission-ready verdict. Remaining original-model
and authorized cloud replay dependencies remain separate.

## Copy-only custody

The [R9-AF custody receipt](R9AF_CUSTODY_20260909.json) indexes the authoritative
backup manifest for the closed captures, original failures, full tensor files,
guards, scopes, actual helper source and current plan/record. Read that manifest's
status and hashes to determine preservation; a prose PASS is not a backup.
The selected root is outside all worktrees on the same disk. Independent-storage
replication remains outstanding. Model payloads stay in the pinned local HF
cache; the credential is excluded from both source and evidence copies.
