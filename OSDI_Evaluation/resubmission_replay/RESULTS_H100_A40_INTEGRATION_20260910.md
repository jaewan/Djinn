# H100/A40 integration review — 2026-09-10

**Current: MERGED locally at b1f6226; selected actual13B A40 five-cut GPU
qualification subsequently passed136/136 at623df4c; retirement-mode GPU
qualification remains pending; PUSHED: no.** See
[fresh qualification](RESULTS_MERGED_A40_QUALIFICATION_20260910.md).
See the appended consolidation record. The initial review below is historical.

The historical request for H100 raw evidence is not a gate on fresh local
acquisition. It remains necessary to independently verify the historical H100
reported results. The fresh A40 qualification uses new local references.

**Initial review: MERGED: no. QUALIFIED: no combined source. PUSHED: no integration publication.**
Stopped at the handoff's unavailable-evidence boundary after bounded review of both
source lines. This report records preparation, not merge approval or a release.

## Source and local custody

Fetched verified origin https://github.com/jaewan/Djinn before inspection.

| Ref | Exact commit |
|---|---|
| A40 runtime parent | `49b11723b0bc818be4961478d814f46ef87b9cd7` |
| H100 delivered parent, origin/h100-delivery-followup | `497fc582ff482728979e8ad0619db4b514e59890` |
| Merge base; freshly verified origin/asplos-resubmission | `655ecab8fe017347d7990b74edc53826d0bff534` |
| Local asplos-resubmission | `0502763d7c93aa04887094ed26e98a0af539924f` |

The isolated branch `work/h100-integration-20260910` starts from the A40 parent
and retains 0502763, 744fcf1 and 49b1172. Its only new commit records this review
and current plan status; runtime remains exactly the A40 parent. No merge commit,
conflict resolution or combined runtime freeze exists. A detached H100 review
worktree preserves the fetched tip. Read-only three-way preview reports two
shared changed files and no conflict markers; that does not establish semantic
compatibility. Full per-line file inventories are in the external review packet.

The active checkout remains untouched: modified master plan (new capacity-A40
owner update), modified REPRODUCING, untracked capacity_a40 and integration handoff
were preserved. This isolated branch does not incorporate that unfinished capacity
work and is not a replacement submission branch. The nested paper repository and
excluded research checkout were not used or modified. Only the existing Python
environment beside that research checkout supplied dependencies.

## Delivered scope and bounded findings

- Disabled-accounting digest guards: implemented and focused tests pass. Enabled
  segmented hashing prefixes the total body length once, preserving the logical
  frame identity; it does not hash each segment as a separate frame.
- Bounded outer framing: implemented. StreamWriter owns partial-send cursors;
  every bounded part drains under a total deadline. Partial failures abort.
  Views/backing remain owned; drain is not a client-receipt/reuse fence.
- Intermediate decoder-view proposal: superseded on the selected model RPC by
  direct reception into fresh final Torch-owned output storage.
- Owned segmented delivery/direct receipt: implemented; one raw socket owner,
  geometry/dtype/body bounds, complete publication and no execution replay.
  Legacy raw tensor-transfer send/send_multi_tensor now refuse before I/O;
  the unsafe old scatter/gather path is not adopted by the model RPC.
- Retained and recompute baseline output materialization: both use fresh pinned
  FP32 CPU storage and producer-stream event completion, then direct final
  client receipt. Historical pageable baselines cannot qualify this comparator.
- Runtime ownership/identity repairs: delivered across registration, ring binding,
  state publication, cancellation, frontend and GPU-memory transitions. Focused
  review covered transport, registration, ring overlap and baseline boundaries;
  full independent review of all 118 H100 changed files remains incomplete.
- Later queue/watermark/page-touch variants: experiment-only, advance gate failed.
  Git confirms djinn/ is unchanged between c217de3 and the supplied H100 tip.
  No production queue-policy adoption follows. Further allocator/transport
  redesign remains proposed and untested.

**Concrete semantic blocker:** A40 retirement/service.py `raw_responses` wraps
`coordinator._send_tcp_request` and requires its EXECUTE_MODEL payload to be
`bytes` before saving the original wire body. The H100 coordinator now returns
`OwnedModelResponse` for that message. The A40 recorder will reject it with
“original wire body/type differs from the decoded response.” Separate branch
unit tests cannot detect this cross-line incompatibility. Preserve the old
capture/reader and implement an explicit versioned owning-response evidence
contract before combined acceptance; do not serialize decoded tensors and call
those reconstructed bytes original wire evidence, or make missing evidence optional.
Other actual-roster/forward adapters using byte decoders also need tracing.

The two textual overlaps are weight_hooks.py and model_cache_v23.py. H100 moves
ring ownership publication/binding under the ring lock and validates registration
content before placement. A40 retains authoritative images via a default-inactive
provider, copies auxiliary state, fences and detaches before reclamation, and
poisons partial retained writes/guard installation/reactivation. A future merge
must retain both mechanisms and exercise tied bindings, generation changes,
lock ordering, failed detach and quiescent reactivation together. No default
retirement mode or allocation policy has been changed here.

## Executed CPU checks and evidence availability

External packet: `/home/anna_yoon/djinn_integration_review_20260910/`.
`commands.json`, complete `h100.log`/`a40.log`, JUnit XML, changed-file inventories,
read-only merge preview, custody verification and SHA256 `MANIFEST.json` are saved.

- H100 tip: 227 tests pass in 7.61 s across owning response/adversarial framing,
  receipt guards, baseline outputs, RPC admission, registration identity and GPU
  ownership fakes (`-m 'not gpu'`).
- A40 tip: 167 retirement image/protocol/service/reader tests pass in 84.18 s.
- Both commands exit zero, with one pynvml deprecation warning each. Python
  3.11.0, torch 2.8.0+cu128, Transformers 4.44.2; CUDA hidden and math threads one.
- Existing negative controls include malformed/truncated data, short-write and
  cancellation failure, independent outputs, registration conflicts, retained
  image corruption and partial-guard poisoning. No new mutation experiment ran.
- These are separate-source tests, not a combined-tree gate, full suite,
  fresh-clone import acceptance, 250-MiB component measurement or GPU qualification.

R9-AK custody manifest is locally available at the unchanged receipt's destination.
All 3,821 files (513,890,282 bytes) matched sizes and SHA256, zero missing/mismatches.
Manifest SHA256: `1dd66f6591d1b1472014ca330f9c3cb01b1dddc8a9e20c9baee95454a095b3b7`.
This rechecks storage custody, not numerical reduction or independent-disk backup.

**Unavailable H100 evidence:** `/mnt/djinn-replay` and
`/home/jaewan/djinn-delivery-evidence` do not exist locally. The delivered report
names `runs/h100_integrated_repair_v1`, its closure/CPU/audit siblings, and
`h100_delivery_followup_cpu_v1`. No reachable evidence mapping was supplied.
Source availability on origin is verified; raw-output hashes, failed captures,
work-order commands, independent references and final closure cannot be verified
from source documents. Historical reported five-cut acceptance used c217de3,
not any combined source. The report pins Llama-2-13B revision
5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1 and input SHA256
5eac3dc92a466fda2db16b59fe6c568ca7eaef6f9125b2b5b55c7ffac5282f56;
these are reported identities, not newly verified payloads here.

## Resume conditions and status

First provide a reachable copy/mount or access mapping for the H100 closure,
full captures, command receipts, references and failed audits; verify the supplied
manifests without changing historical paths/receipts. Then complete source review,
repair the versioned observer contract, merge in isolation, run combined CPU and
large-body gates, and freeze runtime/harness/reader/configuration identities.
Inspect users, processes, ports, locks, GPU/host headroom and ownership before
any GPU use. Run a fresh smallest real-path control followed by full five-cut
actual13B acceptance with fresh same-hardware references, and explicitly selected
retirement-mode/allocation switching qualification. No hardware reservation or
GPU launch occurred in this review.

No comparative measurement was selected or run. After qualification, the next
measurement must prospectively fix a bounded counterbalanced comparison, warmup,
repetitions, complete client/executor/setup/teardown endpoints, equal competent
baseline materialization and resource/abort rules. Existing A40 and H100 percentages
must not be combined. Original cloud/model cells, actual70B comparative acceptance,
publication repetitions and paper reconciliation remain outstanding.

Fresh `git ls-remote` verified H100 at 497fc582 and submission at 655ecab8; no
remote integration ref exists. No push was attempted. The report commit is local
only; no fresh-clone release check is claimed because no release is proposed.

## Owner-authorized consolidation after the initial review

The owner subsequently selected one consolidated branch despite the outstanding
evidence boundary. Merge parents are local review
`4280c6d45997e00e73b05783017f204abee23cfa` (retaining A40 49b11723) and H100
`497fc582ff482728979e8ad0619db4b514e59890`. Branch:
`work/h100-integration-20260910`; worktree:
`/home/anna_yoon/Djinn_h100_integration_20260910`.

Git applied the full H100 line without conflicts. Both shared source files were
inspected after automatic merging: H100 lock-protected ring owner publication
and content validation coexist with A40 default-inactive retained-image provider,
auxiliary copies, detach/fence and poisoning paths. No whole-file side selection,
cherry-pick duplication, runtime policy change or historical evidence edit occurred.
The 118-file H100 change inventory remains in the initial external packet.
The merge also updates these two status documents. The active dirty checkout and
paper repository remain untouched.

This consolidation deliberately leaves the legacy recorder migration as a known
experiment blocker. Separate source availability and CPU passes do not make the
old original-wire recorder compatible with OwnedModelResponse. It must receive an
explicit versioned capture/reader replacement before combined retirement evidence
or timing is acquired. No missing-event gate was relaxed, decoded tensor was
relabelled as original wire, or old qualification receipt reused.

Combined tests and checkout verification are recorded in the completion addendum.
`git diff --cached --check` reports existing whitespace in the imported historical
response_optimization.svg; preserve that artifact unchanged. No new whitespace
fix or source optimization is bundled into consolidation. No GPU job, full-size
component benchmark or comparison ran. No push is selected by this local merge.

### Consolidation completion

Merge commit: `b1f62265d3c968aff37899a7ef108228f60f86f7`. Both 49b11723 and
497fc582 are verified ancestors. Combined-source CPU selection: **394 passed**
(92.64 s); additional ring/turnover selection: **74 passed** (2.00 s).
These disjoint files total 468 passing cases, not GPU qualification.
No test failed or was retried to obtain a pass.

A fresh `git clone --no-local --single-branch` of the merged branch at b1f6226
passed `scripts/replay_source_packet.py smoke-checkout`: 15 entrypoints,
169 imports verified within the clone, CUDA uninitialized, 1,809 tracked files,
clean checkout. A focused clone test selection passed **166 tests** (2.60 s),
repeating owning-response and ring/turnover checks; do not add these repeated
cases to 468. Existing dependencies were reused, not installed afresh.

Complete logs, XML, commands and SHA256 manifest are in
`/home/anna_yoon/djinn_integration_review_20260910/combined/`.
The completion-record commit changes documentation only; tested runtime is the
merge commit above. Both workstreams are consolidated, but legacy retirement
capture migration, missing H100 raw evidence, fresh combined-source GPU gates
and comparative qualification remain pending. No push was attempted; a fresh
remote query still shows submission at 655ecab8, H100 at 497fc582, and no remote
`work/h100-integration-20260910` ref. The active checkout's prior dirty status
was verified unchanged.
