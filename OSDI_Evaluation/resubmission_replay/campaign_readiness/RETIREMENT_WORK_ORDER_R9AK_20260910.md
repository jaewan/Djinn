# R9-AK — proposed bounded immutable-weight retirement comparison

Opening status preserved: PLANNING ONLY, 2026-09-10. R9-AJ has since closed.
Main selection2026-09-10: the owner requests disjoint local work while the remote
H100 agent completes response delivery. Main selects this bounded implementation,
focused CPU gates and, after source/reader acceptance, the six-role A40 diagnostic
below. No production-default change, publication campaign or new novelty gate.
Local branch: `work/retirement-a40-20260910`, starting`0502763`. Do not integrate
the remote work until its owner hands off the finished source and evidence.

Collision boundary: no edits to coordinator/server request delivery, transports,
serializers/codecs, output materialization, white-box baselines or H100 profiles.
Runtime work is restricted to the resident-source seam in`weight_hooks.py`,
`ring_buffer_model_cache.py` and`model_cache_v23.py`, with its default inactive.
Main has approved the cache-owned provider interface after following the existing
permit/fence/detach/reclaim flow. Runtime/image, producer and independent-reader
agents own disjoint files; main owns protocol/guard, source freeze and acquisition.
Preserve the original evaluation priority and the capable native comparator.
No H100/na1 work, downloads, environment changes or full200 repetition is selected.

## Question and existing evidence

The accepted R9-AJ full200 switching reduction passes 418 checks. Native/public
response sums are 321.1026/411.9410 seconds; generation 276.7419/288.2822,
activation 44.1597/46.3379 and victim retirement 0.1898/77.3080 seconds.
The 77.1182-second retirement-interval difference makes retirement a measured
candidate. It does not identify a DMA duration or promise that omitting copies
will recover that interval. The short R9-AJ control's much larger generation
slowdown remains UNKNOWN and must remain in the evidence record.

Hypothesis: with identical authoritative pinned host storage already retained,
omitting resident immutable-weight copy-back reduces the enclosing retirement
operation without changing outputs, ownership, placement or auxiliary state.
This tests the copy decision under retained-host conditions, not the complete
benefit of changing today's allocate-and-copy policy. The existing path also
allocates destinations; historical R9-AJ timings are context, not a matched third
arm. No pure hardware-DMA attribution or stable speedup ratio is selected.

Inputs/provenance to retain, without rewriting their identities:

- `artifacts/resubmission/r9ai_assets_sealed_20260909T232138Z/assets.json`;
- `artifacts/resubmission/r9ai_scope_monitor_v2/roster.json` and its accepted
  actual G50 contract;
- `artifacts/resubmission/r9aj_20260910/switching/control/reduction/` and
  `artifacts/resubmission/r9aj_20260910/switching/full200/reduction/`;
- R9-AJ switching producer `877a8897e2aafea47707dd7f70d7e5ce5443be61`, separate
  captured reader sources, and [the results record](../RESULTS_R9AJ_20260910.md).

Resolve all paths from the selected checkout and explicit CLI inputs. This order
does not assert that a later checkout is identical to those executed sources.

## Exact implementation seams for main's review

Read these routines and their focused tests before implementing. Paths prefixed
`djinn/` or `tests/` are repository-relative; other paths are replay-relative.

| Target | Existing boundary to preserve / proposed narrow use |
|---|---|
| `djinn/server/model_turnover.py::assert_quiescent,handle_control` | Actual task-owned GPU admission guard; no other request, queued execution, live session/KV/persistent/continuation state; worker-loaded allowlist/revision. Do not change. |
| `djinn/server/model_cache_v23.py::ring_turnover_scope,retire_ring_model,reactivate_ring_model` | Cache/model/fingerprint-bound live permit and poisoning. Retain the image under the same cache/model owner across active/retired transitions, not only on a replaceable hook manager. |
| `djinn/server/ring_buffer_model_cache.py::retire_ring_streaming` | Existing CUDA fence, repeated permit/streamer checks, then detach, forget streaming state and reclaim. Do not weaken, bypass or move the fence. |
| `djinn/backend/runtime/weight_hooks.py::_retire_quiescent_to_host` | Only the resident parameter host-source selection/copy branch is the candidate seam. Preserve complete preparation before mutating hooks/bindings, alias checks, root/submodule guards and failure behavior. |
| `djinn/server/ring_buffer_model_cache.py::attach_ring_streaming` and `djinn/backend/runtime/ring_buffer.py::_register_fully_resident` | Registration copies host weights into the ring, then hooks rebind parameter `.data`; retain a separate CPU view before that rebinding. Do not change registration, alignment or H2D work. |
| `djinn/backend/runtime/ring_buffer.py::_forget_retired_registration` | Reclaim only after all known module bindings detach; preserve disjoint neighbors and fractional exclusivity. Do not change. |
| `switching_compare/baseline.py::HostImage` | Reference design for independent backing/object aliases and immutable-host checks; the strong baseline itself remains unchanged. |
| `campaign_readiness/switching/{protocol,service,reduce}.py`, `switching_pilot/{pilot,ledger}.py` | Reuse G50, exact history, source/guard, copy-prefix and endpoint machinery through new explicit adapters. Do not copy decode or retirement loops. |

Proposed new implementation ownership is `campaign_readiness/retirement/`:
`protocol.py`, `service.py`, `images.py`, `reduce.py`, focused `test_*.py`, and
`HANDOFF.md`. Main separately owns strict `campaign_readiness/guard.py` lane
integration and any necessary narrow runtime edit. The implementer must present
the minimal resident-source seam to main before touching runtime code. A scoped
provider/receipt is preferable to duplicating the existing retirement method.
If the seam cannot preserve its safety checks, stop for review rather than
monkeypatching an entire alternative retirement loop.

Any subsequently approved runtime seam must be inactive by default. Ordinary
registration, unregister/clear refusal, streaming, mutable/training workloads
and non-selected models retain their existing behavior. Scope this experiment
to the qualified actual roster's fully resident, dense FP16 parameters with no
persistent buffers; unsupported layout/alias/registration states fail before
mutation. Do not introduce alias packing or generalize the qualified roster.

## Two modes: equal preparation, allocation and fences

Use exact enum values `copy_back` and `reuse_image`, never truthiness/presence of
an environment string. Freeze the public mode before setup; it cannot change
through a request or diagnostic command.

1. Both modes perform the SAME existing setup: load/register each actual model
   once, retire it through the unchanged fenced allocate-and-copy path, and end
   with all three host models retained and an empty active ring. These setup
   copies stay charged. There is no added warmup forward.
2. Immediately after each successful setup retirement, retain independent CPU
   tensor views of its prepared pinned parameter storage. A reference to the
   Parameter object itself is insufficient: later `.data` rebinding changes it.
   A detached CPU view can retain the already independent storage without a
   second payload allocation; a detached GPU/ring view is forbidden. Verify CPU
   device, real pinning, shape/dtype/stride/offset, exact names and alias mapping.
3. The cache-owned image binds model object, fingerprint, resolved revision,
   dtype/layout and image generation. It survives hook-manager replacement and
   reactivation. It is not a checkpoint reload and must never alias ring storage.
   Record the same preparation, integrity-check and binding work in both modes.
4. After setup, missing/invalid authority is an error in BOTH modes, not a silent
   fallback to allocation or checkpoint reload. Validate every candidate source
   before installing retired guards or modifying any binding.
5. In `copy_back`, copy each eligible resident parameter from its exact ring
   view into the PREEXISTING host destination with the existing copy semantics.
   In `reuse_image`, select the SAME destination without that copy. Neither mode
   allocates a new resident-weight host destination during measured retirement.
   Both then run identical detachment, hook removal, reclamation and publication
   rules. Preserve Parameter identity and supported exact aliases; reject other
   aliases rather than silently splitting or merging them.
6. Keep nonpersistent buffers on the current preservation path in BOTH modes.
   Parameters being immutable does not imply rotary/cache buffers are immutable.
   Do not reuse setup auxiliary contents, skip their D2H, or remove reactivation's
   buffer placement/synchronization before cache publication.
7. Reactivation retains the image while copying its weights into the same ring
   through the same registrar. Remove stale-execution guards only after complete
   successful placement and live-permit revalidation. Preserve poisoning after
   partial detach/attach and retryable refusal before mutation.
8. Verify complete authoritative parameter-image digests after setup and again
   after terminal retirement, outside request timers and identically in both
   modes. Include their work in setup/whole-episode accounting. Do not add
   per-token/per-retirement whole-weight hashes or extra CUDA fences for timing.
   The selected trusted immutable-inference profile is not a security boundary
   against arbitrary hidden in-process/device writes; do not claim otherwise.

One additional failure case needs explicit treatment: `copy_back` writes into
retained authority before the old `_djinn_ring_retired` marker is installed.
If any such copy fails, invalidate/poison that image and refuse further public
execution, turnover or reactivation until restart, while retaining the ring
registration. Do not rely solely on the old post-detachment-marker poison test:
that test was sufficient for disposable new destinations, not partially written
retained authority. Preflight refusal before any image write remains nonmutating.
This experiment-specific fail-closed extension must not weaken the default path.

The matched contrast removes copy operations while holding retained allocation,
source layout, preparation, quiescence and fence placement fixed. It does NOT
isolate allocation cost versus today's implementation. It also includes the
software/API-observer consequences of omitting the copy, not just DMA hardware.
A third allocation-policy arm or production-default change needs a later decision.

## Host ownership and memory accounting

Record both logical named-tensor bytes and unique live CPU storage bytes.
The authoritative parameter-image payload is 33,519,663,104 bytes across this
roster in BOTH modes throughout the measured trace. Keep the image alive for
active as well as inactive models. Retired model parameter views alias that
image and must not be counted twice. Compare byte/layout/alias equivalence
across processes, not equality of process-specific pointers/storage IDs.

Extend new-lane observations with the explicit image owner table. The existing
observer's model/registration census alone cannot see the host image of a
resident model. Report the union of image storage, current CPU model bindings,
streamed backing if any, and auxiliary storage; separately expose each owner,
alias, known pinned storage, temporary preparation allocation and lifetime.
Unexpected streamed backing in this selected profile is a refusal, not zero.

Report worker RSS/VmHWM, sampled aggregate owned-process RSS, host availability,
and GPU allocated/reserved/high-water observations separately from that logical
ledger. Allocator-retained freed pinned blocks can keep RSS high; equal logical
images do not prove equal allocator RSS or that image retention costs zero RAM.
`VmLck=0` is not evidence of zero CUDA-pinned memory. The all-process CUDA-pinned
inventory remains unknown unless actually observed. Show terminal model/ring
detachment, release experiment-owned image references after integrity checks,
and final owned-process cleanup; weakrefs must not extend their lifetime.

## Fixed short actual-roster work and bounded order

Use the existing exact 12-request control, not a favorable prefix of full200:

```text
llama7b, phi2, llama7b, mistral7b, mistral7b, phi2,
llama7b, llama7b, phi2, mistral7b, phi2, phi2
```

Each public episode has 12 G50 executions (4 Llama, 3 Mistral, 5 Phi), 6 hits, 6 misses,
4 trace evictions, the same contiguous history/placement, and two final active
models to retire. Freeze the ordered array/digest, policy history and exact
owners before launch. Preserve P23 inputs, batch 1, eager FP16, 50 greedy tokens,
EOS stopping off, all 50 IDs and raw FP32 `[1,1,vocab]` logits (32000/32000/51200).
No hidden warmup, changed prompt, generation mode, seed, victim rule or tolerance.

Prospective mode accounting, to be independently checked against actual events:

| Payload, bytes per public episode | `copy_back` | `reuse_image` |
|---|---:|---:|
| Setup weight H2D and D2H, each | 33,519,663,104 | 33,519,663,104 |
| Trace weight H2D | 67,039,326,208 | 67,039,326,208 |
| Trace candidate resident-weight retirement bytes | 46,996,494,336 | 46,996,494,336 |
| Trace actual weight D2H | 46,996,494,336 | 0 |
| Trace auxiliary H2D / D2H | 16,814,592 / 8,415,744 | 16,814,592 / 8,415,744 |
| Terminal weight D2H | 20,042,831,872 | 0 |
| Terminal auxiliary D2H | 8,398,848 | 8,398,848 |

The zero weight-copy prediction in `reuse_image` requires a complete operational
ledger and successful source selection/detachment; missing telemetry is UNKNOWN,
not zero. Auxiliary numbers inherit the exact selected control and must match
both modes. Do not reuse the old fixed 6,854-event total: omitted weight-copy
events intentionally change it. Derive the exact per-mode event plan from the
frozen tensor inventory and require complete setup/trace/terminal coverage.

Proposed fixed acquisition order, only after main selects this order:

1. One fresh independent two-repeat G50 reference for each of the three models.
2. One fresh unchanged capable native 12-request baseline as contextual anchor.
   Preserve its pinned host images, packed LRU, zero retirement model copies and
   native CPU endpoint. Do not impose ring contiguity or extra copies on it.
3. Four fresh public 12-request episodes in order `copy_back_0`, `reuse_image_0`,
   `reuse_image_1`, `copy_back_1` (A-B-B-A: two observations per mode, 48 public
   requests total). This small counterbalanced diagnostic is not publication
   statistics. No post-hoc order choice, selective rerun or additional sweep.

Accept each new mode's numerical/resource/lifecycle gates before continuing;
failure stops expansion and preserves the failed capture. An unfavorable valid
timing result does not stop the already selected remaining balanced episodes.
Do not use R9-AJ control timings as one of these four observations.

Retain the A40 profile: controlled weights/ring 25 GiB, Text 26 GiB, sampled
whole-group GPU cap 36 GiB with 4 GiB free floor, owned RSS 96 GiB with 16 GiB host
availability floor, client 4 GiB. This roster physically fits the A40; the
smaller controlled budget, not aggregate physical-memory exhaustion, forces
turnover. Keep monitor query timeout 30 seconds and nominal period 1 second.
Use the existing 16990--16994 port map only after each prior owned group is gone
and main verifies availability; no automatic port selection.

Per episode: registration 1200 seconds, startup 180, client 1500, worker exit 60,
outer active role 1800, output free-space floor 8 GiB. Main checks free space
before EVERY role; failed/slow captures are retained. These finite caps exceed
the accepted roughly 269-second short public guard while allowing identical
image integrity/preparation work; timeout is failure, never an omitted sample.
Serialize host/GPU locks and avoid CPU tests, artifact hashes or source scans
from other agents during measured requests. No additional GPU probe by agents.

## Future CLI, capture and reader contract

These interfaces are implementation requirements, not commands available now.
Use a new `r9ak-retirement-contrast/1` scope containing the accepted input links,
exact trace, mode, common-comparison fingerprint, bootstrap/image policy,
resource/deadline values and diagnostic profile. A new `experiment.json` freezes
the six-role order, both mode scopes, outputs and guard paths before acquisition.
Only the public retirement-mode field may differ between the two mode scopes;
all other scientific inputs/source bindings must compare exactly. Reference and
native baseline use the `copy_back` scope with the extension explicitly inactive
outside the public role. Preserve their original scope/provenance when comparing
to `reuse_image`; use the exhaustive declared compatibility rule, not rewritten
reference metadata or a generic ignored-field comparison.

Expected entrypoints under `OSDI_Evaluation.resubmission_replay.campaign_readiness`:

```text
retirement.protocol --assets ASSETS --accepted-control CONTROL_REDUCTION
  --accepted-switching FULL200_REDUCTION --capture-root FRESH_ROOT
retirement.service {reference,baseline,public} --scope SCOPE --out FRESH_OUT
  --i-have-gpu-approval
guard --lane retirement --scope SCOPE --log ROLE_LOG -- PYTHON -B -m
  OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement.service
  ROLE --scope SCOPE --out FRESH_OUT --i-have-gpu-approval
retirement.reduce --experiment EXPERIMENT --out FRESH_REDUCTION
```

The scope builder emits `copy_back.json`, `reuse_image.json`, and the prospective
experiment manifest. Require guarded same-interpreter/module/role allowlisting;
do not expand the guard to arbitrary commands. The reader runs with hidden CUDA
and `-B`, reads raw complete outputs/events itself, and captures its own sources
and exact inputs. It must not import a producer to decide that the producer is
correct. Reuse pure ledger/history/geometry checks with explicit new schema
adapters; never relax old R9-AJ readers or rewrite accepted captures.

Capture producer sources before the first GPU role, including new image/provider
code, every actually changed runtime file, guard adapter, tests, work order and
handoff. Keep that closure unchanged through all six roles; record actual commit
plus copied dirty/untracked sources, not merely a branch label. Capture the
independent reader separately. Check source/checkpoint identity before/after each
role, same device UUID/driver and non-overlapping ownership windows. Restore all
process-local adapters on every exception and verify restoration identities.

Record live worker mode/provider identity and image generation at every lifecycle
transition, exact candidate/copy byte counters, image/storage owners and source
selection decisions. Keep existing copy observers enabled identically in both
modes. Timestamp the existing device fence, complete retirement operation,
source preparation, detach/rebind and reclaim where the selected seam exposes
them; timing-only wrappers must call the original operation exactly once and
must add no fence. If internal intervals overlap or cannot be separated without
material code change, report the enclosing operation and label the rest UNKNOWN.
Never sum nested copy issuance into parent elapsed time or call it DMA time.

Report every response, explicit close, response-to-close ACK, service cycle,
generation, activation, victim retirement, setup, inter-request observation,
terminal cleanup, service and guard episode separately. Paired descriptions may
match model/victim/ordinal across episodes; keep first-use calls and all outliers.
Report both chronological pairs and their direction, not only a pooled favorable
mean. No bootstrap, significance claim, stable ratio or extrapolation to full200.

## Focused controls and failure/acceptance rules

Run tests only after implementation is selected and in a CPU slot, not while
R9-AJ pilots run. Use the pinned interpreter, hidden CUDA, `-B`, one CPU thread,
pytest importlib mode, no cache provider and only targeted files. Existing
protections to retain include:

- `tests/test_r9aa_ring_turnover.py`: actual A-B-A overwrite, Parameter identity,
  disjoint neighbors, exact aliases, second module owners after manager GC,
  fence-before-detach, live permits, partial-failure poisoning, retryable
  preflight refusal and auxiliary placement before publication.
- `tests/test_r9aa_turnover_service.py`: real task guard ownership rather than
  locked state, queued/orphan/live owners, model/revision identity, prohibited
  mutating paths, cancellation cleanup and refusal of poisoned/retired models.
- `switching_compare/test_baseline.py`: independent host/device storage, tied
  objects and strided views, no-transfer retirement, host mutation detection,
  weakref cleanup, strong packed LRU and complete output capture.
- Relevant `campaign_readiness/switching/test_{protocol,service,reduce}.py`
  controls for exact owners/counts, finite guards, copy prefixes and all failures.

New non-vacuous controls must demonstrate:

1. A-B-A really overwrites ring storage, yet retained host views keep original
   values and subsequent full outputs. Retaining the Parameter rather than an
   independent CPU view, or aliasing the ring, must fail the ownership test.
2. Both modes own the same unique/logical image bytes and lifetimes. A missing
   resident model's hidden host image, double-counted retired alias, unpinned
   backing, wrong fingerprint/revision/generation or altered layout is rejected.
3. `copy_back` actually invokes eligible copies; `reuse_image` does not. Removing
   the control's copies, adding treatment copies, returning a constant zero,
   or enabling the wrong mode makes acceptance fail. CPU tests observe actual
   CPU calls/values; they are not fabricated CUDA/DMA evidence.
4. Both modes perform the existing fence and owner checks before detachment and
   reclaim. Missing fences, late reclamation checks, live owners, foreign manager
   bindings, or changed disjoint-neighbor bytes must fail unchanged controls.
5. Auxiliary contents changed by a fixture forward survive retirement/reactivation
   in BOTH modes. Reusing stale setup buffers or bypassing placement must fail.
6. Authoritative-host corruption is detected by integrity checks. An explicit
   mutable-weight counterexample demonstrates why reuse is out of scope for
   training/weight updates; prohibited mutation protocols remain refused. Do not
   claim a checkpoint revision or Tensor version proves absence of arbitrary
   hidden GPU writes.
7. Inject failures before preparation, during copy, after guard/hook mutation,
   during attach/buffer placement and during serialization. No premature reuse
   or publication, lost image owner, continued poisoned execution, or surviving
   adapter/process state may pass. Restored flags must reflect observations.
8. Reader mutations of any complete logits/IDs, mode, owner, history, image census,
   copy-prefix suffix, phase, resource observation or terminal release fail.
   Exact mode-specific zeros require complete ledgers; unknown remains UNKNOWN.

Before accepting a GPU comparison, independently check every declared request
against the fresh repeated native oracle with unchanged model-specific tolerance,
all 50 IDs, exact work/close/lifecycle/history, image integrity/ownership,
operational copy counts, resource caps, source/guard binding and cleanup.
Safety/numerical/capture failure is a failed experiment, not a timing datapoint
to discard. Timing that does not improve is a valid result.

Stop expansion for missing prerequisites, unsupported state, budget exceedance,
interference or source drift. Unexplained mode-dependent generation/activation
timing prevents an isolated retirement attribution, but does not justify dropping
calls or skipping the remaining safe predeclared balanced episodes. Preserve all
records; main decides whether the causal claim remains UNKNOWN or another
separately scoped diagnostic is needed. Do not repair the result by changing
workload, weakening the comparator or fitting a tolerance. A qualified small
reduction may support only the scoped copy-decision hypothesis; production
retention, allocation-policy benefit, publication repetitions and any
physical-memory claim require separate decisions.
