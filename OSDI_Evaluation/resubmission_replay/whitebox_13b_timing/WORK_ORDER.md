# R9-AG — bounded common-endpoint white-box timing bridge

Owner authorizes proceeding with agents and available local/na1 hardware.
No runtime/frozen-package/manuscript edits, downloads, upgrades or commits.
na1 is shared small-model functional qualification only; actual13B and all
comparative timing use the idle local A40 under the unchanged strict guard.
Existing peer jobs are never stopped or reconfigured. No cloud acquisition.

Main owns protocol/support/runner/client/shared guard, integration and docs.
Baseline lane owns `retained.py`, `test_retained.py`; public lane owns
`djinn_arm.py`, `test_djinn_arm.py`; independent lane owns `reduce.py`,
`test_reduce.py` and its explicitly scheduled na1 scratch. No overlapping edits.

## Frozen question and limitation

Measure uncached execution-policy costs at a common complete FP32 CPU-client
socket endpoint: Djinn retained continuation, capable retained worker, and
full recomputation. Reuse AF's exact model, inputs, resources and numerical
oracle. Completed-layer cuts1/10/20/30/39; full-forward-then-publish capture.
All outputs are `[1,2048,32000]` FP32 for actual13B,250MiB each.

This fixture's donor differs only at the final input token, and replacement
changes all final-token channels. A plain donor-input forward is therefore a
legal shortcut for the recompute intervention; qualify it against the sealed
intervention oracle, enforce the precondition and label it explicitly. The
control stores only CPU input recipes, no activation or output cache. It is
not a general arbitrary-patch implementation. Retained uses the independently
qualified RetainedLlama, borrowing immutable context. Do not require unused
Djinn bookkeeping or force needless copies on the baseline.

Output memoization is disabled equally because this is an **uncached execution
microbenchmark**. The known repeated-output history also admits memoization and
bundling as application policies. Consequently this packet cannot establish
application necessity, best achievable application latency or a whole-program
advantage. No new C2/C3 claim follows. No spectacular speedup is promised.

## Shared API — implementation lanes must follow this seam

`spec` is an outer dictionary with `schema="whitebox13b-timing/1"`, unchanged
AF `base_scope`, `mode` (`qualify` or `pilot`), `selected_cuts`, `arms`,
`arm_order`, `warmup_cuts`, `history`, `output_stages`, `reference_identity`,
`endpoint`, `semantics`, `launch`. Base contains existing model/inputs/resources
and VMU policy. Always read model fields from `spec["base_scope"]`.

Main support supplies:

- `validate_child(spec, receipt_path)` cheap scope/config/file-identity checks
  bound to this acquisition's full-hash receipt. Call before any model loading,
  registration or GPU use. No global validation bypass or cross-run cache.
- `load_model(spec, receipt_path, device="cuda:0")`: independent pinned
  FP16/eager resident loader, no Djinn import. Main performs one full payload
  hash before and after each acquisition; nested callers validate its receipt
  and file identities, not eight/ten redundant full scans.
- `write_json(path,value)`, `read_json(path)`, `fingerprint(value)`,
  `owner_name(spec,cut,phase="case")`, and `check_resources(spec, row, client=False)`.
  Owners are `r9ag-{mode}-{case|warmup|control}-cut-{cut:02d}`; foreign controls
  append `-foreign`. `no-owner` is observation-only.

Both lanes supply:

- `worker(spec,out,receipt_path,arm=...)`, synchronous for retained/recompute,
  async for Djinn. Main calls in a dedicated process. `ready.json` binds scope,
  receipt, actor PID, configuration, resource observations and actual address.
- async `connect(spec,out,receipt_path,arm=...) -> (transport,setup)` for the
  GPU-free client. It returns no model values or worker state to the client.
- `transport.execute(owner, ids=None, **request) -> (CPU_tensor,metadata)` async.
  Requests: `op="capture"`, `cut=zero_based`, `role="recipient"|"donor"`;
  `op="resume"`, `handle`, `update="identity"|"donor_all_channels"`, optional
  `donor`. Metadata includes `session_id`, `continuation.handle` on capture.
  Baseline handles may use its own representation; never fabricate Djinn IDs.
- async `transport.phase(owner,"IO_WAIT"|"COMPUTE") -> receipt` and
  `transport.close(owner) -> {"status":"success","session_id":owner}`.
- sync `transport.diagnostic(command) -> dict`, observer-only except one owned
  control backing removal. Commands: `mode` with mode; `begin_episode` /
  `end_episode` with owner; `stats` with owner and stage; `events` with start;
  `drop_backing` with owner and handle; `resources`; `stop`.
  Stats/events/faults/mode changes refuse during an open pilot episode.
  Qualify mode records module visits/contexts/errors in memory. Pilot mode
  uses the exact unwrapped production method; mode receipts prove that choice.
- `transport.disconnect()` synchronous connection close, after stop/cleanup.

The baseline uses a normal TCP socket at port15994. Main owns the framing
helper: length-prefixed JSON request/response metadata and a complete contiguous
FP32 byte body. Send memoryviews, receive into a fresh final CPU buffer; no
Torch multiprocessing tensor reducers, CUDA IPC or shared-memory output handle.
These are the declared socket semantics, not a ban on shared-memory comparisons
under a separately named co-located transport contract.

## History, clocks and evidence

One episode: recipient full capture -> donor full capture -> park -> restore
-> identity -> donor intervention -> identity again -> close. Restore-inclusive
first response runs from restore request start to identity CPU receipt; later
resumes are resident. The recompute control's park/restore are explicit no-ops,
not claimed physical activation parking. Its successful recomputation is legal.

`qualify` has no warmup and all five cuts; observations/refusals may intervene
and its episode wall is diagnostic only. `pilot` has one full cut10 warmup,
then all five cuts in order. One three-arm block, prospectively ordered
recompute -> retained -> Djinn; no significance claim from one observation.
Setup/cold registration remain separate, not asymmetric cold ratios.

Main client captures all eight request start/end clocks, full decoded CPU output
endpoints, episode start/close completion, retained CPU output bytes and process
HWM. Hold only one episode's five independent outputs until close, then save,
hash and reduce; all I/O/diagnostics must stay outside pilot episode. Enforce
actual4-GiB client cap (small profile2GiB), including serialization transients.
If it fails, preserve the failure; do not subtract gaps and call the remainder
an observed clean episode. Save warmup outputs separately, never mix into ratios.

Report skeleton (main finalizes exact nested fields in protocol.py):
`{schema,scope_sha256,spec,arm,setup,qualification,episodes,final,completed}`.
Episode: `{cut_count,owner,warmup,start_ns,close_completed_ns,calls,outputs,
durable_after_close_ns,resources,mode_before,mode_after}`. Calls are the ordered
eight named operations with client `start_ns,end_ns`. Outputs map the five stage
names to full tensor file/shape/dtype/bytes/clock metadata. Qualification records
per-cut states, actual visits, typed controls and final cleanup separately.

## Acceptance and sequence

CPU framing/producer/independent raw-reducer mutations first; one shared-na1 small
qualification acquisition of each arm. An immutable remote source copy may
acquire these functional outputs while the independent reader's final custody
wrapper/tests finish locally; that is acquisition only, never acceptance or
pilot admission. Its exact older unused reader source remains captured, and the
later executed reader receives its own source/seal. Qualify original outputs and actual visits, physical
retained state/pinning/reclamation, owner/refusal behavior, no live resources at
close (inert CLEANED leases allowed), and mode transitions excluding diagnostic
work from pilot calls. Frozen source/config must link qualify and pilot modes.
Then local actual13B qualification of the new bridge, followed by one pilot if
all gates pass. Controls use disposable owners outside the measured episodes.
No score-based retry, tolerance relaxation, output projection or omitted cut.

Main independently checks sealed whole-output tensors against the AF references,
complete cases/clock ordering/shape/resource/source/guard evidence, every output
written after close, empty owned GPU contexts and no invalid inference from
unequal endpoints. The independent reader may reuse the older **reader's** pure
geometry/storage primitives, not producers/runtime. Copy verified closed data
outside worktrees using the existing custody helper. Publish neither a loss nor
a win until its actual common-endpoint gate passes; a pilot is not a campaign.
