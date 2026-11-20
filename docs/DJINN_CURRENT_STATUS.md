# Djinn current status

Updated 2026-11-02. Read this page, the [implementation plan](DJINN_IMPLEMENTATION_PLAN.md), [deployment profiles](CONSOLIDATED_PROFILES_20260922.md) and [reproduction guide](../REPRODUCING.md).

## One-candidate workflow study: source stop

The authorized bounded study selected FiftyOne's published basic image-similarity
workflow, covering CLIP indexing and App/SDK sample-ID queries. The compatible
source pair is FiftyOne `b91cc2c` and Brain v0.25.0 `dc50ec1`. The decision and
independent reviews are in the [study packet](/home/anna_yoon/Djinn_transactional_private/20261102_workflow_decision/DECISION.json).

The native workflow stores embeddings and similarity/view state on the host.
Its same-process model cache already reuses a matching live CLIP wrapper. GPU
weights, cached features and the latest hook activation may persist, but the
next image-ID query does not consume or reconstruct the previous GPU activation.
This selected workflow supplies no demonstrated consequential private GPU
continuation or independently useful client blocked by that continuation.

The study closes at its source/control gate: no native application execution,
GPU trace, Djinn port, dependency change or replacement candidate was selected.
This is not a measured negative GPU result or a general rejection of managed
continuations. Actual pauses, physical capacity, movement costs and comparative
application benefit remain unmeasured. The core published recipe is distinguished
from optional lifecycle examples and from an unobserved agent-generated history.
Current runtime qualification, the startup repair and earlier C2/C3 stops remain
unchanged. Any future work needs a newly supplied concrete workflow requirement;
historical plans do not automatically select another candidate or campaign.

## Startup resource isolation: repaired and A40 checked

The authorized follow-up fixes incidental owner construction in maintenance,
inspection and close. These paths now inspect existing KV, swap, persistent-state
and activity owners. Real KV eviction/restoration and VMU allocation defaults stay
unchanged. A busy swap-pool snapshot defers reconciliation; audit reports unknown
backing instead of treating contention as missing state.

Four frozen A40 cycles, baseline/candidate/candidate/baseline, passed 140 exact
full 1-MiB output checks across 40 client session lifetimes. In both baselines,
the VMU Text pointer matches an active 22,791,847,936-byte allocator block
(21.2265625 GiB), including 917,504 bytes of allocator padding. Both repaired
workers have zero live Torch CUDA allocation after client close, with 4 MiB
reserved and approximately 328 MiB of NVML process memory. This is scoped
resource isolation, not a claim that the worker consumes no GPU memory.

Complete two-client lifecycle medians were 150.91/154.01 ms in baseline cycles
and 149.78/145.93 ms in repaired cycles. These small samples are descriptive;
they establish neither a latency speedup nor statistical equivalence. Every
worker exit returned the A40 to 1 MiB with no compute owners. The repair changes
two runtime files; the private F7 transport candidate remains unretained.
See the [engineering report](/home/anna_yoon/Djinn_transactional_private/20261101_startup_resource/REVIEW.md).

After integration, the canonical server CPU roster passes 848 cases, including
19 new controls. The affected lifecycle suite separately passes 260 cases with
three explicit hardware deselections. Both have zero skips; the counts overlap.

The earlier C2 comparison remains closed and inconclusive. The new allocation
attribution concerns these fresh instrumented cycles; it does not establish the
cause of the historical timing variation or retrospectively identify its allocation.

## Preserved bounded comparison: closed at preparation

The user-selected C1/C3/C2/adjudication sequence is complete through its stopping
rule. Exact source and evidence are in the [decision packet](/home/anna_yoon/Djinn_transactional_private/20261101_c2_c3/DECISION.json).
Selected C1 remains closed for the isolated qualified source. C3 found no
demonstrated program-specific lifetime-code advantage across the three frozen
changes. Its common-8192-byte/no-explicit-deletion callable proposal passed a
direct-Core CPU check; it is distinct from the qualified CUDA comparator and
establishes no GPU allocation bound.

The clean cost-study apparatus passed 22 CPU controls and both two-client CPU
routes. Four fresh A40 preparation acquisitions then completed 1,536 episodes
and 3,072 exact full 1-MiB snapshots with native CPU replay, actual client decisions,
source/ownership checks and clean closure. None of the fixed warmups 8/16/32/64
passed the original common quarter-window rule, max(0.25 ms, 3% of the window
median). They failed 7/8, 8/8, 8/8 and 6/8 required checks respectively. No
reference or paired run began; the 32 remaining acquisitions are closed, not an
allowance to retry. C2 is INCONCLUSIVE: no confirmatory ratio, confidence interval
or 20% target decision. The cause of the temporal variation is unattributed.

A material physical observation survives independently of the timing stop. In
both Djinn pilots, worker Torch allocation remained 22,791,847,936 bytes
(about 21.23 GiB) after managed state parked and after both clients closed, while
participating managed ownership/charges drained. The control had zero live Torch
CUDA allocation and 4 MiB reserved at those boundaries. These are process allocator
observations, not a violation of the participating 16-MiB session allowance or a
whole-process bound. A source audit finds a reachable path from unconditional
KV reconciliation through HostSwapPool construction to eager VMU Text backing;
no allocation-stack or counterfactual run proves the exact residual owner or its
effect on latency. All four worker exits returned the A40 to 1 MiB/no owners.

No runtime, dependency or canonical test/helper change was made. The prior tiny
transport screen and its NO-retention decision remain unchanged. No application
search, paired performance rerun, architecture expansion or firstness claim follows
from this round. Profile-startup resource isolation is a concrete engineering
candidate; this decision selects no further implementation or acquisition.

## Preserved selected C1 qualification

**The isolated F7 transport candidate now passes the selected two-arm C1 device
conformance gate using the separately qualified process monitor. All eight fresh
A40 acquisitions pass. At that packet's close, the canonical runtime matched its 334-file baseline;
selected correctness qualification is distinct from canonical retention and from
performance or application benefit.** Final closeout and the root-finalized
performance outcome belong to [the new decision packet](/home/anna_yoon/Djinn_transactional_private/20261101_monitor_device/DECISION.json).

The new evaluator source is
`/home/anna_yoon/Djinn_transactional_private/20261101_monitor_device/evaluation/`.
It uses the unchanged isolated two-file F7 runtime candidate and the exact
CPU-qualified ownership monitor. Original source seals, failed campaigns and
monitor-attribution records remain preserved separately.

| Gate | Result and scope |
|---|---|
| Native CPU transport | Four repaired controls retire frame backing at five seconds; omission of the new borrow handling restores the native retained edge. This is a pinned CPython 3.11.0/Linux native path. |
| Server and private CPU | 859 candidate server cases retained through exact source continuity; 133 fresh private cases, including the original 107 and 26 receipt/wiring cases, pass. Independent clients and nonreturning-call containment also pass. Counts overlap targeted tests. |
| Fresh composed CPU | Eight acquisitions pass: 14 histories per arm and 51 full 1-MiB output identities. |
| Fresh A40 selected C1 | Eight acquisitions pass: 14 histories per arm and 51 full 1-MiB output identities, with actual role/source, pending/completion, delivery-retirement, ownership and cleanup evidence. F0–F8 are the selected device histories. |
| F9 generation binding | Retained, separately source-bound shared CPU proof; it was not reclassified as a new device F9 experiment. |

The fresh device order was Cstar2, D2, Cstar1, D1, Cstar3, D3, Cstar4, D4.
Each cell retained its 120-second service and 15-second cleanup allowance;
completion oracles, physical five-second retirement gates and workloads were
unchanged. Successful monitor receipts require complete census and known cleanup,
no uncertainty/issues/signals/survivors, and the actual history coordinator PID.
All selected GPU cells returned to the saved baseline with no compute owners.

F8 completed a safe native join of real pending CUDA work before injecting
completion uncertainty. It qualifies quarantine and process replacement, not
driver-hang or nonreturning-kernel recovery.

Performance closeout: **inconclusive; no canonical retention**. The final
screen completed four baseline-only 16-KiB jobs, each with 577 exact receipts and
512 measured intervals, then stopped at the declared stationarity gate. The
first job's 64-request window medians spanned 11.1595 microseconds, exceeding
the fixed 10.180455-microsecond envelope. Its four run medians were
0.506725–0.513510 ms. No 1-MiB calibration or candidate timing job started.
This supplies neither a candidate regression nor a no-regression result.

The first screen failed before timing because backend configuration removed its
injected private port. The next one-response smoke reached receipt but rejected
a fileless module during source recording. Both sources and failures remain
unchanged. A final separately frozen harness captures the port before sanitation
and validates genuine namespace packages against the selected source root;
it does not skip unknown modules. Six provenance controls, two actual import
censuses and all four fresh one-response smokes pass. These corrections alter
no runtime, workload, sampling, threshold, socket or affinity policy. The final
screen retained its original 24-job/300-second maximum and stopped without retry.

The transport candidate, test roster and process monitor remain isolated;
all 334 canonical runtime Python files matched the baseline at that close. Selected C1 is
complete for this source/profile. C2 service cost, application benefit, general
PyTorch coverage and broad performance equivalence remain unqualified.

### Preserved earlier stops and attribution limits

The earlier F7 packet is
`/home/anna_yoon/Djinn_transactional_private/20261101_f7_repair/`.
Its original A40 campaign accepted two group-1 cells and stopped at its third
acquisition on an unreadable descendant environment. Three cells were consumed;
five never started. That campaign was not resumed or relabeled as passing.
Historical PID1679424's role and access-denial cause remain unknown. The later
monitor qualification and the separate fresh eight-cell result do not identify
that child or prove universal descendant attribution.

The isolated monitor repair in
`/home/anna_yoon/Djinn_transactional_private/20261101_monitor_repair/`
passed 20 pure-fake tests, five real CPU controls and two CPU group-3 integrations.
A failed normal-exit fixture was preserved; a separately sealed wait-first fixture
passed all five controls without weaker checks or longer bounds. The monitor
preserves first failures, drains proven owners through repeated observation errors,
and never gains signal/reap authority over unknown processes. Its actual launch
handles and token/birth-proven descendants use pidfds, with no numeric/group
signal fallback. These CPU proofs do not resolve the historical unknown PID.

Native FIN attribution demonstrated a response view retained through a stored
`BrokenPipeError` traceback independently of the P1 observer. The candidate
expires only its own new view on the verified native synchronous send-or-copy
path and retires helper aliases in terminal blocks. It preserves native exception
diagnostics, caller/foreign views, admission and GPU lifetime policy. Unsupported
paths keep their earlier borrowing behavior. Qualification does not establish
all foreign-transport lifetimes or whole-process RSS/VRAM bounds.

The earlier P1 packet is
`/home/anna_yoon/Djinn_transactional_private/20261031_comparison_p1/`.

The separately frozen callable-control gate passed 105 private tests using
PyTorch `2.8.0+cpu`, before the composed harness extension.
Two independent CUDA-free client processes submitted their own callables through
the existing supervisor to a separate CPU worker: four full 1-MiB phase outputs
matched the P0 reference, and a fifth exact continuation succeeded after the
other owner closed. Participating storage/accounting drained. A separate witnessed
nonreturning CPU call was contained by child termination; the real replacement
rejected old authority and completed fresh exact work. This is process-policy
evidence, not CUDA fault recovery or durable state continuity.

Independent reviews reproduced and closed temporary-bound, parked-component
destination-accounting, renewal-lock and reply-validation defects. Final checks
also cover device-context-entry hold cleanup, duplicate writable argument handles
and semantic request fingerprints. The control has one independent core and uses
the explicitly credited common framing/admission/supervisor substrate. Its trusted
callable profile does not claim the managed tensor operator sandbox. Expired idle
sessions have opportunistic reclamation; bounded background orphan reclamation
has not been established for this control.

The 382-input source seal stayed unchanged through formal validation; all 334
production runtime files match the preceding qualified baseline. Separately,
56 cases from 41 mapped Djinn selectors and six original callable-helper checks
passed. These earlier CPU results are not pooled into the later selected device C1 gate. That CPU stage
made no production runtime, dependency or GPU changes. The historical November 1 device stop remains failed evidence; the later
selected C1 result uses its own source seals and prospective eight-cell allowance.
Neither old allowance is an instruction to retry. No comparative timing, speedup or application benefit
follows from the earlier CPU gate. Decision and exact evidence links: `DECISION.json` and
`VALIDATION.json` in the private packet.

The comparison's P0 feasibility gate is complete and passes fresh red-team review.
Evidence and the source-refined contract are in
`/home/anna_yoon/Djinn_transactional_private/20261031_comparison_p0/`.
Four exact-geometry CPU API probes and eleven canonical reducer checks passed;
the native reference fixes 768 primary and 12 structural-change output identities.
This is one-process CPU fixture/source evidence, not CUDA/deployment qualification
or a comparative result. All-add outputs remap to original handles and need no
episode release; allocating variants require explicit temporary retirement.
The contract permits opaque per-arm versions and stronger control failure atomicity.
P0 selected the bounded P1 adapter build. Its CPU implementation and later
selected device C1 qualification are recorded separately above; performance
closeout has its own source and evidence gate. No runtime/dependency/GPU
changes were made in P0. Missing identical software does not establish firstness;
conformance, service cost, integration burden and application consequence remain
separate outputs.

**The pending-connection follow-up reproduced and repaired generation/dispatch
misattribution.** Under a controlled stopped-listener fixture with the default
backlog, a genuinely SYN_SENT connection selected for generation 1 completed
against generation 2 on the reused port. A synthetic fatal response from 2 was
then attributed to 1, leaving the actual responder current. This is a demonstrated
pressure/fault-conditioned supervisor defect, not ordinary incidence or tensor
corruption evidence.

The supervisor now checks generation identity and process liveness immediately
before its first backend write, without an intervening await. Stale connections
return the selected old generation's failure without forwarding or replaying the
request, fencing the successor or holding a lock through connection establishment.
Three native candidate controls passed, including zero target application-write
bytes and usable successors. All 829 combined CPU tests passed; restoring only
the original handler fails the two new prewrite regressions. Five owned CPU child
generations exited in each native acquisition. Independent review accepted the
repair. One runtime file changed; no GPU work or network configuration changes
were needed. The additional healthy-path process poll has not been qualified for
latency equivalence. Baseline and repair evidence:
`/home/anna_yoon/Djinn_transactional_private/20261031_generation_pending_native/` and
`/home/anna_yoon/Djinn_transactional_private/20261031_generation_binding_repair/`.

The initial generation-binding investigation completed three native CPU
controls without selecting a repair. Our earlier ordinary pre-connect race
schedule was overstated: on the pinned CPython numeric-loopback path, native
connect initiation precedes the first suspension. All five observed sockets were
already established at native connect return. A deliberately delayed established
old connection failed against its original generation after replacement; the
successor survived and received only an independent follow-up, with no replay.
The fatal-health control also fenced the correct responder. These are supervisor
controls with owned CPU protocol children, not CUDA fault or managed OPEN tests.
At that stage, genuinely pending connections remained unqualified: the proposed
subagent pressure probe was blocked and was not executed or retried then. The
subsequent user-authorized local study above supplies the missing evidence. The
earlier ordinary controls remain valid and no generation-lock patch was needed.
Initial evidence:
`/home/anna_yoon/Djinn_transactional_private/20261031_generation_binding_investigation/`.

**M1 is complete: the minimal callable control matched the selected ordinary-error
completion guarantee.** Twelve CPU preparation tests and eight fresh A40 cases
passed. Every device case established pending work before release and exact
follow-up output. Moving the control's existing synchronization into `finally`
made ordinary errors return after GPU completion. All successful arms used one
explicit fence. The original plain-error path returned with work pending, while
its component-validation path already completed through synchronous D2H.

This closes ordinary-error completion alone as a unique or necessarily complex
comparative contribution. It does not establish lifecycle equivalence, latency
equivalence, full Ray/Djinn performance or application utility. Unknown-completion
quarantine, cancellation, mutable/retained roots, leases and transport were outside
the contract. The private two-line control is not a production-ready adapter.
Production runtime was unchanged; the A40 returned to 1 MiB with no owned process.
Evidence and explicit stopping decision:
`/home/anna_yoon/Djinn_transactional_private/20261031_comparative_milestone/DECISION.json`.
No further acquisition or application port follows automatically from this result.

The terminal-handler backing repair is **retained and independently reviewed**.
Native reset evidence demonstrated a stored exception's traceback owning the
handler's response frame. The repair drops only `payload/view/response` references
after bounded close attempts and before existing credit release. It adds no owner,
await, transport change, admission change or GPU-lifetime policy.

The native-exception regression fails the baseline and passes the repair while
preserving exception identity, message and handler traceback. All 825 CPU tests
pass. All eight real-bytearray candidate replay cells show zero frame-site bytes
at immediate, one-second and five-second quiescent checkpoints, versus retained
16,777,376 bytes immediately in both native baseline resets. Baseline lifetime
varied with automatic GC; the second native repetition retained its frame through
five seconds and exposed the concrete owning edge. This is scoped deterministic
terminal-reference retirement, not a universal physical-memory bound.

A setup-only governor permission failure collected no timing samples. The first
measured short-window calibration then failed before candidate timing. Both remain
preserved. One separately preregistered synthetic CPU TCP-receipt study passed
its longer-window gate:
four fresh calibration and four fresh held-out baselines, then four counterbalanced
pairs, with 4,352 exact requests including warmups. Paired candidate-minus-baseline
medians were -0.00041 to +0.00344 ms for 16 KiB and -0.35055 to +0.38722 ms for
16 MiB, within frozen 0.25/0.56116-ms tolerances. This does not establish equivalence
or a speedup. Short-window variability persists: the largest eight-sample-window
median spread in the longer study was 1.320 ms for 16 MiB. The old gate remains
failed; the new gate qualifies a different, longer-window median screen.

Final device qualification passed 16 selected A40 custody tests and exact 16-MiB
delivery locally and through na1 with GPU-free clients. Stats completed during
the fixed pause in 2.73/7.44 ms. Source/worker identities and cleanup checks passed;
owned processes exited, governors were restored and the same A40 returned to its
1-MiB baseline. No new sanitizer, throughput, general-PyTorch, raw-LAN or graceful
shutdown claim follows. Evidence:
`/home/anna_yoon/Djinn_transactional_private/20261031_retirement_implementation/`.

Three fresh reviewers completed five discussion rounds on delivery ownership,
GPU/network integration and primary-source lessons from existing systems. They
converged on bounded native CPU attribution before a conditional alias-retirement
repair; no new manager, transport or admission reduction is justified. The
[completed follow-up](DJINN_IMPLEMENTATION_PLAN.md#five-round-delivery-review-proposed-next-sequence)
records the controls, observer restrictions, failure cases and qualification.
The review itself ran no jobs; the subsequent authorized implementation and
qualification above are now complete. No further acquisition is selected.

The bounded delivery/lifetime sequence is closed. D1 is implemented and
qualified: exact 16 MiB output arrived locally and from na1 in 3.080/3.197 seconds,
including the fixed three-second pause; independent control completed in
3.45/11.01 ms within that pause. Worker identities stayed stable, output ledgers
and supervisor reservations returned to baseline, no owned processes remained and
GPU memory returned to 1 MiB. This is receipt/control/cleanup over loopback and SSH
forwarding, not throughput, demonstrated backpressure or graceful shutdown.
The evaluator patch changes four files and no production runtime source.
Evidence: `/home/anna_yoon/Djinn_transactional_private/20261031_delivery_implementation/D1/RESULTS.json`.
S1 completed its bounded diagnosis without selecting a production fix. D2's
candidate proved input-body retirement with quota unchanged and passed CPU/device
and local/na1 correctness gates. It was **not retained**: baseline upload medians
were 82.100/82.174/81.932/59.103 ms, failing the frozen 2.460 ms cross-worker
envelope before any candidate timing. No retry or time amendment followed. The
supervisor and candidate-only tests were restored exactly; at that rollback all
368 D1 frozen files matched and the restored CPU gate passed 821 tests. The later
terminal-only cleanup above is a separately qualified change.
The independently justified test-only server-completion-boundary correction stays.
D2 evidence: `/home/anna_yoon/Djinn_transactional_private/20261031_delivery_implementation/D2/RESULTS.json`.
D3 completed eight CPU framing cohorts in 84.99 seconds: 18 exact full-payload
receipts, eight local refusals before worker dispatch and four intentional
disconnects. At the four-by-16-MiB completed-frame checkpoint, the old response
charge was 276,825,568 bytes versus 67,193,863 live traced bytes. This is scoped
diagnostic evidence, not an RSS saving, safe new bound or capacity improvement.

An important disconnect caveat prevents an admission change: the immediate
cleanup sample still contained 67,109,504 bytes at the response-frame allocation
site, despite zero budget counters and empty transport queues. At that cut,
native ownership, persistence and accumulation remained unqualified. The later
native study above demonstrated the terminal handler reference in a stored
exception traceback; external-root, accumulation and universal lifetime claims
remain unqualified. Ordinary successful-delivery controls did
not retain those frame allocations at their cleanup samples. Worker payload
owners/handlers retired and all owned processes exited. No forced GC, additional
cohort or speculative runtime patch followed.
The existing admission policy remains unchanged. The subsequent repair above
does not qualify lower reservations or every helper/foreign-transport alias.
No additional acquisition is selected. Original D3 evidence:
`/home/anna_yoon/Djinn_transactional_private/20261031_delivery_implementation/D3/RESULTS.json`.
The [current plan](DJINN_IMPLEMENTATION_PLAN.md)
defines independent gates, rollback and caps; it selects no application search.

An extra historical evidence/citation check reported 37 failures and 104 passes:
24 claim entries cite absent evidence, 12 historical memos cite absent paths and
the sealed-discrepancy artifact is absent. Its gated inputs do not include the
four documentation files updated in this pass. These checks are separate from
the server CPU gate (821 tests then, 825 after the latest repair); the repository
is not universally green.
No historical evidence was fabricated or assertions removed. Details:
`/home/anna_yoon/Djinn_transactional_private/20261031_delivery_implementation/HISTORICAL_CITATION_CHECK.json`.

The bounded R/G plan is complete: both repairs are retained. R makes inventory
truthful after interrupted placement and preserves busy-entry reclamation vetoes.
G checks each operator's argument Tensor objects, including keyword `out`,
instead of rescanning every retained handle before and after each node. It changes
one production file; admission, movement, lifetime and completion authority stay
unchanged.

Under the qualified local A40 protocol, H128/N8 interpreted observation medians
fell from 9.854–9.923 ms to 8.287–8.344 ms across four alternating-order pairs:
15.3–16.1% lower latency. H means retained handles, not clients; two backing
allocations and a full exact 16 KiB output were fixed. Low-H and warm-FX controls,
mean response, cold observation and required close showed no regression beyond
their frozen per-cell envelopes. These finite screens do not prove equivalence,
tail behavior or general application/network speedup.

An initial baseline preflight failed its historical close envelope. That earlier
study had qualified only recurring medians. A new fixed 16-worker baseline-only
auxiliary calibration was frozen before any candidate timing; all 32 comparison
workers then passed. The failed preflight remains preserved. CPU allocation and
temporary performance governors were matched across arms and restored afterward.

G's final validation: 821 CPU tests; 52 ordinary A40 tests, 5 legacy controls and
58 additional A40 region checks; per-file sanitizer coverage of 52 memcheck,
24 racecheck and 24 synccheck cases. Counts overlap. Two CUDA-free na1 clients
passed source-matched exact execution against the updated local A40 worker,
including shared state, aliases, parking and surviving-owner checks. All owned
processes exited; GPU memory returned to 1 MiB. At that gate all 334 runtime files
matched its qualified candidate. The later repair above changes one of those
files and has separate qualification. Evidence:
`/home/anna_yoon/Djinn_transactional_private/20261031_g_comparison/RESULTS.json`.

No scheduler, transport, operator expansion or application campaign is selected.
Broader research conclusions and the earlier sanitizer/slow-consumer limitations
below remain separate from this bounded engineering result.

## Implemented system

Independent GPU-free Python clients retain decisions and logical tensor handles; shared workers execute admitted tensor operations and own backing. Managed sessions support shared immutable state, private staged mutation, aliases/views, explicit release, parking and dependency-only restoration. Regions describe work; backing identity, versions and completion govern storage preservation.

`managed-tensor-v1`, `model-v1` and compatibility routes have different contracts. Current compiled FX regions are read-only; interpreted mutation and legacy/retained phases retain their own publication ordering. GPU execution remains serialized, while completed CPU output delivery can proceed independently. Autograd, arbitrary Python metadata/custom operators, general transparent PyTorch and durable worker recovery are not qualified.

The admitted profile has 42 ATen overloads, float32/int64/bool, a default 16 MiB retained-session allowance, a configurable 512 MiB retained ceiling and 256 handles. Read-only region temporaries have a separate opt-in allowance. Wrapper GC is not remote release. Resource inventory is observation, not admission or whole-process memory accounting.

## Earlier qualification and continuing limitations

The preserved packet is `/home/anna_yoon/Djinn_transactional_private/20261030_remote_correctness/`. It is evidence for its frozen source, not a release certification for subsequent edits.

| Gate | Result | Scope |
|---|---:|---|
| Clean CPU | 763 passed | Same count repeated with CUDA visible; zero skips |
| Ordinary A40 | 52 passed | Combined process; five additional legacy controls |
| Sanitizers | 52 memcheck / 24 racecheck / 24 synccheck | Explicit per-file processes, descendants instrumented; counts overlap |
| Two-host correctness | Passed | CUDA-free a401/na1 clients, owned A40 worker on a402, SSH forwarding |

**Combined-process memcheck lifetime assertions remain unresolved:**42 passed, 10 failed. Native control probes reproduce retained references after a preceding selected-stream test without a Djinn request; matched controls pass. This supports narrower instrumented coverage, not closure of the combined failure.

The earlier October 31 six-job A40 diagnostic reproduced the retention after plain Torch
CUDA preludes, including a default-stream version and a selected-stream version
without the prelude sleep. No prelude and an empty pytest prelude passed. Every
probe retained the same real pending-work witness and disabled-GC assertions;
all sanitizer device-error summaries were zero. The measured probe still uses
Djinn's thread-state capture/activation, so this is not a complete pure-Torch
reproducer. The exact retaining owner, matched non-sanitized behavior and
normal-GC accumulation remain unresolved; no production cleanup patch follows.

The subsequent S1 study completed 11 fresh-process jobs in 50.26 seconds.
A complete raw probe with no Djinn imports reproduces retention under memcheck;
matched ordinary single-operation probes pass. With sanitizer, both GC-off and
automatic-GC cases grew from 64 to 2,048 live storage bytes across 32 operations;
allocator allocated bytes grew from 1,024 to 32,768 while reserve stayed 4 MiB.
The matched no-prelude repetition retires everything. This is finite retention
growth, not proof of asymptotic unboundedness or failure of a full GC collection.
All pending-work witnesses held and sanitizer device-error counts were zero.
The exact retaining root remains unknown; combined-process lifetime qualification
remains unresolved. Evidence:
`/home/anna_yoon/Djinn_transactional_private/20261031_delivery_implementation/S1/RESULTS.json`.

The remote smoke checked exact outputs, sharing, private mutation, aliases, dependency restore, surviving owners, orphan reclamation and committed-reply-loss refusal without replay. Slow-consumer output delivery **timed out**; only responsiveness and eventual reclamation passed. Shutdown detection passed; supervisor exited 0, outer launcher ended -15 after two SIGTERMs, no owned descendants remained. No worker-crash recovery or exactly-once shutdown claim.

The October 31 delivery audit found that the fault proxy forces a tiny receive
buffer and buffers the whole upstream response before forwarding to the client.
A matched CPU socket control delivered 16 MiB in 3.019 seconds after a three-second
pause with default buffering; the forced tiny buffer timed out at 11 seconds
after receiving only 233,472 bytes. This demonstrates harness confounding, not
the exact historical timeout cause or successful current remote delivery.
Seventy-eight focused CPU tests passed. A faithful successful-delivery gate and
output-owner accounting were still needed at that audit; D1 above subsequently
qualified its narrower receipt/control/ledger contract. The audit also identified redundant
supervisor ingress references and conservative response-admission charges as
separate optimization candidates. D2 was not retained and D3 selected no admission
edit, as recorded above; no speedup is claimed.
Evidence: `/home/anna_yoon/Djinn_transactional_private/20261031_delivery_lifetime_audit/ASSESSMENT.json`.

Source identities:

- Runtime measurement: 368 files, SHA-256 `6d86e36821a931a2f18073be8343687b997b763c3dc70a112757446720dd82ea`.
- Runtime/qualification input manifest: 872 inputs, SHA-256 `567a2bde919bd745382d2d43685d2eb2dcb555d87c288d6eae229be7175a1fe2`.
- Preserved source preview: 2,357 files, manifest SHA-256 `e3cf2864d42f53f5c4d81f781c826786e4d236cc8b60eced7a7c9f1eb2b141ef`.

Recent correctness repairs address pre-admission Device/schema validation, restore-capacity admission, interrupted parking recovery, known-completion retirement and partial shared publication. Unknown completion retains custody/accounting and requires worker replacement. A deployment restart clears process-local code caches; live-session recovery is not implied.

## Research and performance interpretation

Controlled state consolidation and client-defined remote tensor programs are demonstrated. A consequential comparative advantage over capable reusable centralized/callable controls remains unestablished. Equal expressivity does not refute an interface; nor does successful implementation establish its comparative value. No new research build follows automatically from these engineering tasks.

The completed October 31 responsibility audit traces twelve obligations across
the existing GPT-2, SAM2 and separately labeled SD1.5 DIFT studies. The programmable
Ray control already accepts changed programs and enforces schema-aware write
restrictions; it does **not** already qualify Djinn's renewal, placement and
full exception-custody duties. M1 now narrows its L05 uncertainty: ordinary-error
completion can be supplied by moving the existing fence into `finally`; unknown
completion and the combined lifecycle contract remain unqualified. The separate
typed actor and incomplete private
custody adapter cannot be combined on paper into a qualified generic control.
Reusable infrastructure can be valuable even once: repeated application-specific
reimplementation or prior user suffering is not a prerequisite. Its complete
comparative cost and utility remain unmeasured.

No new demonstrator or application search is selected. GPT-2's required donor
values can legally reside with the client; complete SAM2 and DIFT execution still
exceeds the admitted tensor route. G's interpreted node-planning improvement does
not measure a repair of the historical GPT-2 episode gates: recurring certified
`observe_many` uses opaque-key planning, which bypasses that loop. Evidence and
source-linked responsibilities:
`/home/anna_yoon/Djinn_transactional_private/20261031_responsibility_ledger/RESPONSIBILITY_AUDIT.json`.
This reconciles existing evidence, not another independent negative application
trial, a market assessment or a current-source application performance result.

Performance depends on regime and source. An earlier two-host retained-phase campaign observed 143–146 ms complete-turn medians for 4 MiB compute versus143–148 ms central TCP, but 39 ms for 16 KiB fine operations versus 2.0–2.4 ms central. Two repetitions per arm support descriptive ranges only; the control had fewer guarantees. These are not measurements of the final repaired source. Historical actor comparisons concern a narrower interface and do not price a hypothetical general graph actor.

Raw experiments, failed gates and frozen source remain intact. Historical contracts and claim-gated evidence are retained for reproduction, not as an active work queue. Removed documentation and obsolete planning packets are recoverable through [cleanup](REPOSITORY_CLEANUP_20261003.md#2026-10-30-consolidation).
