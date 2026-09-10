# R9-AJ — original-evaluation pilot preparation after actual qualification

Authority: master plan §§14.53 and 14.56. Preserve the owner's draft-led replay
priority: actual-model switching, overhead/cache ablation, separately owned
13B/H100 white-box work, and the later 70B/L4 cell. No new application or novelty
requirement is introduced. **At drafting, R9-AI actual qualification is pending.**
This order permits parallel CPU preparation; it does not declare those gates
passed or authorize either agent to launch GPU work. Main accepts qualification,
integrates source and chooses the next bounded acquisition.

## Outcome, boundaries and ownership

Prepare one actual named-model 200-request switching pilot and one small matched
P128 repeated-forward pilot. Do not start publication repetitions or the
original 100-warmup/1,000-measured-forward campaign yet. Preserve existing scopes,
captures and historical identities; new upstream revisions/inputs are
current-build revalidation, not recovered submitted-cloud identities.

Use the current clean submission checkout and pinned environment described in
`REPRODUCING.md`. Derive paths from the checkout and explicit CLI inputs. Never
embed an A40 home directory, credentials, cache root, or machine-specific lock
path in source. Do not alter the separate H100 workstream or acquire H100/na1
without main scheduling. No production optimization is authorized by the
predictions below. No installs, checkpoint substitution, manuscript edits,
full-suite runs, Git index/branch changes, commits, or pushes by agents.

| Lane | Own new files under this directory | Work |
|---|---|---|
| Switching agent | `switching/{protocol,service,reduce,test_protocol,test_service,test_reduce}.py`, `switching/HANDOFF.md` | Freeze actual 200-request scope; adapt existing acquisition seams; independently audit the complete declared history |
| Forward agent | `forward/{protocol,service,reduce,test_protocol,test_service,test_reduce}.py`, `forward/HANDOFF.md` | Bounded-memory P128 repeated forwards; prepare non-vacuous plan-cache instrumentation/control |
| Main | Common guard/integration, acquisition/result index, master-plan update | Review both lanes, resolve shared schema, freeze source, schedule GPU and accept evidence |

Agents may read each other's work and report defects, but do not edit another
lane. Do not edit `actual_roster/` or historical helpers. Reuse qualified seams
through explicit process-local adapters; restore temporary bindings on error.
Propose any genuinely necessary shared/runtime edit to main before making it.

Read first: master §§14.41–14.45, 14.53, 14.56; `actual_roster/WORK_ORDER.md`,
`SERVICE_HANDOFF.md`, `protocol.py`, `service.py`, `reduce.py`, `guard.py`;
`original_axes/READINESS.md`. Relative package paths below are under
`OSDI_Evaluation/resubmission_replay/` unless prefixed `djinn/`.

## Lane 1 — actual 200-request switching

1. Build a **new** `r9aj-actual-switching-pilot/1` scope from the sealed R9-AI
   actual assets and accepted numerical contract. Preserve all three checkpoint
   manifests, actual P23 inputs, batch 1, eager FP16 weights, greedy 50 tokens,
   EOS stopping off, and complete raw FP32 final logits plus all 50 IDs.
   Model vocabulary is 32000/32000/51200, not the tiny 128 vocabulary.
2. Reuse the existing `switching_pilot/protocol.py` recipe unchanged except the
   explicit original-model rank mapping: Python 3.11 `random.Random(20260909)`;
   `choices([llama7b,mistral7b,phi2], weights=[1,1/2,1/3], k=200)`.
   Freeze the full sequence, generator, counts and canonical digest before GPU
   acquisition. Both arms receive precisely this trace. No seed/trace search,
   favorable-prefix selection or reroll. Keep the 25 GiB controlled weight/ring
   budget and separately charged alignment, auxiliary tensors, Text arena and
   whole-process/device limits unless main declares a different hardware profile.
3. Reuse `switching_compare.baseline.run_reference/run_baseline`,
   `switching_pilot.pilot.worker/client`, its lossless `ledger`, and
   `switching_policy.policy`'s independent history checks. Actual R9-AI service
   already adapts the G50 profile and normal turnover; do not copy decode loops
   or revive `ModelSwitchCoordinator`. Initial GPU caches are empty after host
   preparation; first kernel use remains charged inside the trace.
4. The capable comparator keeps immutable pinned host images and byte-budget
   LRU. Do not force it to reload checkpoints, reconstruct host weights or obey
   the ring's contiguous-allocation constraint. Legacy reload-only arms may be
   labeled explanatory controls, not the main alternative.
5. Generalize the reader's **declared exact** trace length/owners and final
   counts from 12 to 200 in the new adapter. Do not replace exact counts with
   permissive minimums. Check every output/ID, revision, owner, close, observed
   physical placement, copy-prefix integrity, hit/miss/eviction and final
   retirement. Native-reference reuse requires explicit model/input/dtype/
   attention/output compatibility and complete source/hardware provenance;
   never rewrite a reference's original scope to make it compare equal.

The current public endpoint is a complete wire response; the baseline endpoint
is complete CPU output in a native retained worker. Label those endpoints and
report response, explicit close, full service cycle, setup and episode time
separately. Do not call the native arm an RPC-equivalent service or subtract an
unrelated RPC tax. A first instrumented exploratory comparison is acceptable;
unfavorable results do not invalidate correct mechanisms or license a weaker
baseline. Publication claims require their own prospective repetition/order plan.

### Structural prediction, not an outcome or an optimization mandate

For the declared recipe and current actual aligned/unique weight sizes, the CPU
policy model predicts 125 Llama, 44 Mistral and 31 Phi requests, with 116 hits,
84 misses and 83 evictions **in both arms**. Actual ring and unique-weight
footprints are equal: 13,476,831,232 / 14,483,464,192 / 5,559,367,680 B. Therefore
the old stand-in's tied-weight packing gap is not predicted in this cell.

There is still a structural asymmetry to measure: current
`djinn/backend/runtime/weight_hooks.py::_retire_quiescent_to_host` copies resident
weights D2H to reconstruct host state, whereas baseline `HostImage.retire`
retains its immutable authoritative CPU image. The predicted trace-only Djinn
resident-retirement D2H is 991,433,342,976 B, excluding setup/final retirement;
predicted activation payload is 1,005,916,807,168 B. These are byte predictions,
not observed traffic, transfer time, speedup or a causal share of a future gap.
First acquire observed movement and operation intervals. A host-retention
optimization would need a separate main decision, host-memory accounting and
requalification; do not implement it from this arithmetic alone.

## Lane 2 — bounded P128 overhead and plan-cache preparation

1. Retain the original overhead roster: **GPT2, Phi-2, Llama-2-7B**. New Mistral
   P128 coverage does not silently replace GPT2. Resolve the existing pinned
   GPT2 scope/assets and qualify that cell on the current build; no large-model
   download or different checkpoint choice is implicit. Reuse accepted actual
   Llama/Phi 128-token vectors. Record each model's full raw output geometry and
   dtype: the existing GPT2 head is FP16, selected Llama/Phi heads FP32. Do not
   force the actual-roster FP32 assumption onto GPT2 or normalize one arm alone.
2. Prepare a fixed small pilot: two warmup and five measured full forwards per
   arm/model, plus two independent native oracle outputs. Use one retained model
   per worker for those calls; register/place it before warmup, close each
   request's session, and retire/release only after the block. The current R9-AI
   one-register/one-forward/retire loop is **qualification**, not steady state.
   Publication 100/1000 counts remain a later, separately frozen campaign.
3. Reuse `actual_roster.service.forward_inputs/drive_p128_request`'s tensor-input
   and ownership contract where sound, and `forward_overhead.acquire`'s separate
   native/public timing boundaries. The full 128-position logits must reach CPU
   in both arms. Native inputs start on CPU as on the client; account actual
   H2D, GPU forward, output materialization and complete public response without
   pretending one timing partition is a causal decomposition.
4. Public kwargs are tensor-only: input IDs, all-ones mask and positions 0..127.
   Effective `use_cache=True` and return-dict defaults must be observed at the
   worker. No decode request, output projection, retained KV across independent
   forwards, or hidden extra generation. Preserve native/public full-output
   equality, actual cache length/bytes and close cleanup at qualification.
5. Make response capture bounded. Both current P128 client designs append every
   full wire payload to a list. 1000 Llama FP32 responses alone would retain
   16.384 GB, before other copies, and exceed the 4 GiB client cap. Consume/capture
   and release each reply before the next request. Keep every complete agreed
   numerical output and decoded metadata on disk for independent reduction;
   do not substitute token samples or hashes for full output evidence. A
   deduplicated artifact may serve identical decoded/public values only after
   an explicit full-value equality check and with unambiguous references.
6. Separate qualification instrumentation from timing. The current
   `p128_worker_observation` reads CUDA inputs/masks/positions to CPU lists inside
   execution; that synchronization must not be called ordinary service overhead.
   Use the instrumented contract run to qualify a separately declared lean timing
   mode. Preserve guards and full CPU-client output, and check mode identity and
   equal outputs. The G50 copy wrappers also run inside execution; if retained,
   call the result instrumented and quantify their effect before stronger claims.
   Disabled copy telemetry means UNEVALUATED, never zero movement; retain the
   separate instrumented placement/copy qualification and its scope linkage.
   Detailed inventories, extra response decoding, disk writes and hashing remain
   outside per-response timers but must remain visible in whole-episode accounting.
7. Prepare, do not assume, the plan-cache ablation. Inspect
   `djinn/server/meta_simulator.py::MetaSimulator/get_plan/_simulate_on_meta`
   and `djinn/server/hybrid_executor.py`'s live consumer. Record actual cache
   capacity, hits/misses/evictions, successful estimator calls/failures, and
   whether the resulting plan is consumed. Default capacity is 1000. A bounded
   harness-only zero-capacity versus default-capacity construction may reuse
   the same estimator; never bypass it or change admission/model work. Require
   a real cached hit and corresponding avoided successful estimator invocation
   before claiming cache benefit. If plans always fail or never hit, label the
   ablation unqualified/non-applicable and report that fact. The live plan is
   observability-only: no plan-driven allocation/no-OOM claim follows.

## Integration, tests and launch gates

Deliver each lane's exact schema/CLI, dry run, source list, focused test commands,
remaining blockers and handoff before main merges. Agent tests use hidden CUDA,
Python `-B`, importlib pytest loading and disabled pytest cache; no full suite.
At minimum test: 200 exact trace cardinality/digest and wrong order/owner/revision;
full model-specific logits and ID mutations; missing/replayed ledger prefixes;
unknown resources; changed scope and missing guard; restored adapters on error;
P128 mask/position/defaults; missing/duplicate response; failed close; phase
classification; bounded reply lifetime across repeated large CPU tensors; and
cache counters/invocation controls that fail when the intended distinction is
removed. Passing tests are preparation evidence, not GPU or performance evidence.

Main must accept the relevant R9-AI full G50/public P128 gates before launching
the corresponding pilot; an available native reference alone is insufficient.
Main freezes source and inputs, runs one short new-driver control, independently
reduces it, then may run the one predeclared bounded pilot. Sources/readers must
be captured separately if independent CPU review overlaps acquisition. Each GPU
role gets a fresh owned process group, nonconflicting ports, complete stdout/
stderr, ongoing GPU/process and aggregate RSS monitoring, finite deadline,
cleanup and preserved failed captures. Hashes/large file copies are not inference
work. Both compared arms use the same local device and interference discipline.

Declare separate registration/startup/client/outer deadlines and output-disk
requirements before launch. Old forward children hardcode 300 s; actual-roster
roles use 1800 s, startup 180 s and worker-exit 60 s. Do not assume the old 300 s cap
fits an enlarged capture, or remove timeouts. Derive a conservative finite
budget from the accepted small control plus setup/capture costs; a timeout
remains a recorded outcome, never an omitted slow arm.

H100 adaptation is a separate explicit profile, not an A40 name substitution.
Current actual guard requires `NVIDIA A40`; rederive device/VMU/host limits,
paths and locks on the real H100, preserve the declared controlled 25 GiB weight
budget, and rerun numerical/resource qualification on that hardware. Do not use
an A40 oracle/timing as H100 qualification, a shared-functional guard for exclusive
timing, or the other H100 session's 13B approval for this roster campaign.

Stop and report to main on numerical/lifecycle/resource/source drift, foreign
GPU activity, non-finite/truncated outputs, missing prerequisites, unsupported
cache semantics or a required scope/runtime change. Preserve the failure; do
not widen tolerances, change seeds, drop requests, weaken the comparator or
search new applications. An unfavorable qualified pilot is still completed
work. Main then chooses publication repetitions, a specific causal diagnostic,
or claim revision; no positive performance outcome is promised by this order.
