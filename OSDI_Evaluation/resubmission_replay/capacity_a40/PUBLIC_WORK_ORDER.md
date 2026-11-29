# Public capacity correctness gate — 2026-09-10

This work adds no production change and makes no timing claim. The existing
native guard gains an explicit `--runner public` route with unchanged locks,
host/swap limits and owned-process cleanup. The public adapter extends the old
capacity worker/client strings at checked insertion points, captures the actual
generation tensor, and preserves executed source copies. No second forward
substitutes for the returned generation logits.

Tiny route qualification: TinyLlama revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`, P48/G4, 0.5 GiB ring,
two exact slots, eager FP16, GPU-free ghost client. Full checkpoint rehash.
One public acquisition against the preserved native `tiny_final` capture.
The initial reader passed all 27 checks, including exact IDs and final logits,
physical pinned streamed/resident blocks, actual ring capacity, revision and
cleanup. Evidence: `artifacts/djinn70b_readiness_20260910/tiny_public_v1*`.

Next, frozen before actual70B launch: revision
`3aba440b59558f995867ba6e1f58f21d0336b5bb`, P48/G2, 34 GiB ring,
two exact slots, registration policy with separate aliases, eager FP16. Text/
Data/Stack ratios 0.85/0.10/0.05; require VMU-backed ring, no private fallback.
Use the same host guards and a 3600-second total deadline including checkpoint
rehash. No automatic retry or resource-limit widening after failure.

The v2 reader explicitly compares the first G public IDs and native raw-logit
row G-1 from the preserved `primary36_v2` G50 native history. Native EOS must be
disabled. Exact equality is the prospective rule; a mismatch triggers diagnosis,
not tolerance tuning. This prefix check is valid for deterministic autoregressive
generation without cap-dependent processors. It does not establish G50 execution,
all intermediate public logits, numerical robustness across prompts, or timing.
The tiny capture is also rerun through v2 before actual70B launch.

On a completed short gate, acquire P48/G50 only with a separate work-order
extension. On a resource abort, preserve artifacts and identify the phase and
observed memory categories before selecting further work. Do not call that a
model correctness failure, baseline victory, or general device-capacity limit.

## Causal repair extension after the first G2 attempt

The first actual70B attempt ended after 926.34 seconds overall. The configured
2410-second registration wait was cut off by the owning-transport wrapper's
300-second default. No resource guard fired; no generation occurred; cleanup
completed. The client misleadingly reported the configured budget as elapsed
time. The capture is preserved as `actual70b_g2_v1`, not a capacity failure.

The repair propagates the explicit ghost-registration budget through that
wrapper, only for REGISTER_MODEL. Other operations keep their default. CPU
tests reproduce the lost-override failure and check default caps, cancellation,
invalid budgets, and measured-versus-configured error reporting.

Before a second actual70B attempt, run one fresh TinyLlama G4 public
qualification with the repaired runtime. If that passes, a single fresh G2
attempt is authorized by this work order with the same checkpoint, input,
34 GiB ring, slots, exact oracle, 3600-second deadline and resource guards.
This is a changed-source causal check, not another unchanged trial. No further
attempt, resource widening, or G50 extension is included.

## H0/H1 provenance and E0 use-boundary gate — 2026-09-13

Current-session handoff execution: one affected small public qualification,
following the CPU controls in `artifacts/h0_h1_repair_20260913/`. Runtime source
is frozen by `candidate_source.json` (SHA256
`a27c78917683e6a9e33dd7611a30197efdaf5b520c9ec80aedd5dec79e324cdb`),
HEAD cb12ee83c924a2027f2f5498ae43dbe3b4d8e734 plus the recorded patch and new
provenance/physical observer files. No runtime edits during acquisition.

Freeze TinyLlama revision fe8a4ea1ffedaf415f4da2f062534de366a451e6,
P48/G4, eager FP16, 0.5-GiB VMU ring, two exact slots, bounded host backing.
Use the existing raw-RSS guard (112 GiB, 10-GiB availability floor, 256-MiB
owned swap limit) and a 300-second total deadline per arm. First run the small
GPU-origin/staging controls under the same coordination locks; then acquire
public and native sequentially. Native retains the prior 0.5-GiB GPU / 4-GiB
CPU envelope. Rehash the pinned checkpoint against the preserved receipt.

Public `--physical-use` observes every block's actual bound tensor bytes before
compute across two full G4 requests. Checkpoint tensor digests are independently
derived from safetensors; the /4 reader re-derives them and retains /3 checks.
After those outputs, one G1 diagnostic request alters a cloned streamed source
in that worker and must refuse with E0_PHYSICAL_SOURCE_MISMATCH. It never writes
a checkpoint file and is followed by worker teardown. No request is retried.
Acquisition receipts bind outputs, observations and executed source. Physical
readbacks synchronize and these acquisitions make no service-timing claim.
Keep /3 explicitly available for historical structural verdicts; use /4 for
this changed acceptance contract. A failure remains evidence, not permission
to relax a guard or automatically repeat the operation.

## Local red-team repairs and paired observation modes — 2026-09-13

The current user authorized straightforward repairs from
`docs/H0_H1_E0_RED_TEAM_AUDIT_20260913.md`. Freeze the repaired source in
`artifacts/redteam_fixes_20260913/candidate_source.json` after affected CPU
checks. Use the same Tiny revision, P48/G4, eager FP16, bounded 0.5-GiB VMU
ring, two exact slots, raw-RSS guard and 300-second deadline above.

Acquire two separate public workers sequentially: one without the physical
observer for normal asynchronous numerical/structural correctness, then one
with the observer and its isolated wrong-source refusal. Both retain the two
complete G4 requests and exact native oracle. Reuse the preserved native
`artifacts/h0_h1_repair_20260913/tiny_native` only after verifying its source,
checkpoint, inputs and guard; no new native timing is needed for these fixes.
Record the uninstrumented verdict explicitly as structural `/3`, and the
physical verdict with the now-default `/4`. Neither acquisition is a service
performance comparison. Keep changed source and old captures distinct.

Worker observation `/3` retains the full fingerprint. The previous observation
truncated it to eight characters; do not reconstruct or overwrite old receipts
to satisfy the stricter identity gate. `/4` currently qualifies disjoint resident
allocations; an independent contract for qualifying shared resident aliases is
deferred. No actual70B launch, host-policy change or performance campaign is
part of this repair extension.

## Prospective contract and independent aliases — 2026-09-13

The authorized panel integration adds a `/5` acquisition contract. Freeze source
after integration checks with `freeze_contract.py`; retain its canonical SHA256
as the expected identity. The contract includes both arms' complete captured
Python source inventories, checkpoint and input identities, runtime versions,
the exact repeated-request endpoint, placement/backing policy, observation modes,
host guard policy, ownership/unknown handling, sampling coverage and requested
execution/cleanup deadlines. Contract creation never overwrites an existing file.

The selected small cell retains TinyLlama revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`, P48/G4, eager FP16, bounded 0.5-GiB
VMU ring, two exact slots, 112-GiB raw RSS, 10-GiB availability floor, 256-MiB
owned-swap limit, 300-second execution and 120-second cleanup deadlines. The
8-GiB managed host-payload reservation covers participating owners and pending
allocations; it is a separate limit from process RSS and excludes library
temporaries/process overhead. Do not infer full physical ownership from it.
The loader buffer allowance is frozen at 16 MiB and retained immutable sources
are disabled for this no-turnover Tiny cell. Guard and writer set these values
before worker initialization, overriding ambient host-policy environment values.

`run_contract.py` prints exact commands by default. Its explicit `--execute`
route acquires one fresh native reference and separate normal, physical and/or
service-profile public workers sequentially, reduces each through `/5`, and
stops on the first failed arm without retry. Normal/physical/profile are distinct
recorded modes. Profiling never enables per-tensor physical readback and does not
establish publication performance. The guard checks the frozen contract before
launch and records its binding; both guard and runner seal their own artifacts.

Supply `--contract PATH --contract-sha256 SHA256` to the reducer to select `/5`.
Without a contract, the default `/4` remains a historical, nonprospective reading;
explicit `/3` remains structural/numerical. Old receipts are never reconstructed
to satisfy a new prospective contract. Matching alternative guard policies in
old captures establish paired consistency only. `/5` compares them to the
caller-selected frozen policy and refuses a post-hoc change even when both arms
use the same new policy.

For alias qualification, an independent meta construction of the named
Transformers architecture establishes repeated Parameter identity; a tying flag
or equal-valued unrelated weights is insufficient. Fresh checkpoint tensor bytes
must agree for every serialized group member. An omitted tied name requires an
existing verified canonical member and explicit architecture permission. Only
exact shared resident spans in these groups are allowed; partial overlap and
streamed aliases are refused. The actual runtime's parameter groups and resident
placement must match that independent permission. Unknown adapter semantics
cannot qualify. `separate` remains the default selected policy; `exact` must be
frozen explicitly before testing a shared-resident cell.

New service observations bind a worker UUID and cache-issued placement
incarnation, content/descriptor identity and full fingerprint. Request/pass IDs
and immutable-image generations retain their separate meanings. This adds no
retirement history to an acquisition that did not exercise retirement.
