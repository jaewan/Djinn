# R9-AJ forward lane — bounded retained P128 preparation

The producer is frozen; main owns source integration, all GPU launches and
acceptance. No GPU/remote work, checkpoint download, installation, runtime
change, Git mutation or full-suite run was performed by this lane.

Producer hashes:

- protocol.py: 0ea7646b08961f21957ef9a2c33626d2256612bae1e5bcb2f5dea25d7a90b288
- service.py: dcb6af3ef12ee827084ab655c340a1eb81441b8885c493c0393a4ba4471e94a8

## Scope and commands

Schema is r9aj-p128-forward/1. The original overhead roster remains GPT2,
Phi-2 and Llama-2-7B. Each scope preserves all three identities and selects
exactly one model per fresh retained worker. Llama/Phi inputs and manifests are
copied unchanged from the accepted R9-AI scope. The scope embeds that original
scope and its canonical digest; no old evidence scope is rewritten.

GPT2 uses the existing 607a30d783dfa663caf39e06633721c8d4cfcd7e revision and
R9-AC P128 vector. Its existing scope is the archival
20260909_r9ac_forward_scope_v2/{protocol,summary}.json; pass that directory
explicitly. The selected config hash is
0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4;
the 548,105,171-byte safetensors file hash is
248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707.
The original artifacts remain in the old evidence-bearing checkout, and the
snapshot already exists in the same local HF cache as the actual assets.
No replacement checkpoint or download is implied.

### Reconstructing the GPT2 prerequisite on another checkout

The archival directory is not required. With the pinned checkpoint already in
the target machine's cache, run the existing **CPU-only prepare role** from the
clone, explicitly setting its cache root (the old helper has an A40-specific
default, which must not be used on another machine):

~~~text
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
HF_HUB_CACHE=EXPLICIT_HF_CACHE_DIRECTORY HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -B -m OSDI_Evaluation.resubmission_replay.forward_overhead.acquire \
  prepare --out FRESH_GPT2_SCOPE_DIRECTORY
~~~

Pass that new directory as `--gpt2-scope` below. Use only this old helper's
prepare role; its old native/public arms do not qualify the new experiment.
Main executed this reconstruction in the submission checkout at
`artifacts/resubmission/r9aj_20260910/portable_gpt2_scope/`: ready/source-unchanged
true, GPU-executed/CUDA-imported false. Its metadata reproduced all three
already-frozen R9-AJ forward control scopes exactly on this machine. Other
machines necessarily record their own cache paths and source identity. This
portability check is not an H100 hardware-profile or numerical qualification.

### New forward scope and acquisition commands

All command paths below are explicit caller inputs. Run from the submission
checkout with the pinned Python 3.11 environment in REPRODUCING.md.

~~~text
python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.forward.protocol \
  --actual-scope ACTUAL_ROSTER_JSON --gpt2-scope GPT2_SCOPE_DIRECTORY \
  --model gpt2 --stage control --mode instrumented --cache-capacity 1000 \
  --out FRESH_SCOPE_JSON

python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.forward.service \
  dry-run --scope FRESH_SCOPE_JSON --out UNUSED_FRESH_DIRECTORY

python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.guard \
  --lane forward --scope FRESH_SCOPE_JSON --log FRESH_GUARD_LOG -- \
  python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.forward.service \
  ROLE --scope FRESH_SCOPE_JSON --out FRESH_ABSOLUTE_CAPTURE --i-have-gpu-approval
~~~

The guard requires the same absolute interpreter path for both Python
positions. GPU roles are reference, native, public; _worker and _client
are internal children and require the inherited exact R9AI_GUARD binding.
load_scope(path, verify_payloads=True), fingerprint, file_sha, and
cache_root are the common guard's pure protocol API.

The reference role writes two independent ordinary HF forward outputs.
Stage control executes one native/public qualification call.
Stage pilot executes exactly two warmups and five measured calls in each arm.
The model is registered/loaded once per worker, weights remain resident, each
request closes its own unique session, and retirement/release follows the
entire block. No hidden forward is used to warm setup. Normal public registration
places the ring weights; normal first-forward placement moves the auxiliary
buffers, charged to the control/first warmup. Main explicitly selected this
unchanged setup behavior. Both arms receive CPU IDs, mask and positions.

~~~text
CUDA_VISIBLE_DEVICES='' python -B \
  -m OSDI_Evaluation.resubmission_replay.campaign_readiness.forward.reduce \
  --reference REF --reference-guard REF_GUARD_STATUS_JSON \
  --native NATIVE --native-guard NATIVE_GUARD_STATUS_JSON \
  --public PUBLIC --public-guard PUBLIC_GUARD_STATUS_JSON \
  --out FRESH_REDUCTION
~~~

After that instrumented control independently qualifies, create a new scope
with --stage pilot --mode lean --qualification FRESH_REDUCTION/reduction.json.
Retain the original reference capture if its complete contract, source and
device are compatible. The reader does not rewrite its original stage or mode.
The lean launch gate verifies the sealed acceptance receipt, linked trio of
sealed captures/guard files, current producer-source identity and unchanged
model/resource/placement profile. The independent reader re-audits that entire
instrumented trio, actual device/driver, inputs/defaults/lifetimes and full
outputs, then compares those complete values against the lean outputs.

Main's prospective per-model order is GPT2, Phi2, Llama7; for each, fresh
reference2 → native control1 → public instrumented control1 → independent
acceptance → lean native/public2+5. One cell can progress without waiting for
every other cell. The current GPT2 forced-ring 25-GiB/Text26-GiB setup differs
from R9-AC's threshold/default-placement 1-GiB profile and needs this new control.
Prior GPT2 timing is not reused as current timing qualification.

## Evidence, timing and resources

Full outputs remain [1,128,50257] FP16 for GPT2, [1,128,51200] FP32 for Phi,
and [1,128,32000] FP32 for Llama. Native/public values are never normalized in
one arm. The public wire carries only long input IDs, an all-ones mask, and
positions 0..127. Root observations verify effective true cache/return-dict
defaults, absence of prior KV/generation, exactly one actual CUDA forward, full
raw head geometry, actual cache bytes/length/device and cleanup.

Each public response occupies one ReplySlot, then writes its complete
.wire and .pt before the next request. Extra decoding, validation and disk
capture happen after response and close timers. The decoded/public tensor file
is shared only after an explicit complete exact-value comparison. No list
retains wire responses or output tensors. The independent reader parses the
saved v2 single-tensor wire framing itself, verifies exact lengths and EOF,
and compares every decoded value and metadata field with the saved artifact.

Public instrumentation has two declared modes:

- Instrumented: CUDA input value reads plus the inherited model-copy wrappers,
  with the complete checked append-only copy ledger.
- Lean: no CUDA input value reads and original Tensor.to/copy_ methods,
  verified by actual method identity. It retains lightweight root/input/output
  metadata and CUDA-event observations. Its raw observer frames preserve
  copy_totals=None and UNEVALUATED, because the inherited delta reader
  correctly rejects unknown totals. The small finite block retains repeated
  setup-copy metadata; it makes no O(N) campaign-memory claim for that metadata.

Both modes retain real admission, ownership, session and ring guards. Detailed
resident inventories, observer calls, full response re-decoding, disk work and
hashing are outside response timers. They remain visible in capture, episode,
status and outer guard intervals. Setup, response, explicit close, complete
service cycle, capture and whole-role times are distinct. Native means a
complete CPU result in a retained native worker; public means the complete
wire response and CPU result. Neither is relabelled as the other's endpoint.
CUDA event intervals include stream launch gaps, not pure kernel busy time.
Partitions are not causal fractions or an RPC-tax subtraction.

The reader verifies full output, cache and ownership metadata, one retained
model/worker/load, unchanged resident weight bindings, stable auxiliary bindings
after the first forward, exact close cleanup, final retirement, every copy
prefix/count/total/direction/operation interval, and the declared setup →
first auxiliary placement → no repeated model movement → final retirement
sequence in instrumented mode. Lean movement remains UNEVALUATED.

GPT2 has one exact tied pair, `transformer.wte.weight` / `lm_head.weight`.
The unchanged full-resident registrar allocates and copies all 149 parameter
names (326,074,368 bytes); binding the last name makes the pair share the final
77,194,752-byte span. The first allocated embedding span is then unbound, not
free or omitted from the registration. There are 148 nonoverlapping unique
live weight spans (248,879,616 bytes). Retirement deduplicates the same tensor
object, so weight D2H is the unique byte count while reclaimed ring capacity
remains the named allocation count. The reader checks this exact pair, the
sole unused first allocation, the final tied span, named/unique byte totals,
and the unique-object retirement receipt; it does not permit arbitrary aliasing.

The first actual GPT2 control exposed two reader-only mistakes in these
distinctions: final D2H was incorrectly expected to equal named ring bytes,
and live intervals were incorrectly required to equal all named allocations.
Both are corrected without producer, scope, runtime or capture changes. The
original failed reduction is retained; a fresh reduction must re-audit the
complete captures before any qualification or lean timing claim.

The unchanged A40 resource envelope is 25-GiB weight/ring, 26-GiB Text, 36-GiB
sampled aggregate GPU allocation with 4-GiB device headroom, 96-GiB sampled
owned-process RSS with 16-GiB host headroom, and a separate 4-GiB client cap.
Ports are 17990..17994. Startup, registration, client, worker-exit and outer
active deadlines are respectively 180, 1200, 1500, 60 and 1800 seconds. These
finite initial budgets are inherited conservative qualification bounds, not
budgets inferred from an unexecuted control. Main must accept the short control
cost before launching the pilot; no timeout is omitted or changed after outcome.

Required free disk per role is three raw public-output equivalents per declared
call plus a 2-GiB source/metadata reserve. For a seven-call pilot this is
2,417,665,280 / 2,697,986,048 / 2,491,547,648 bytes for GPT2/Phi/Llama.
The guard/role outer time includes source capture and checkpoint verification;
the response timers do not. Inference timing does not include a model hash pass.

Each role contains protocol.json, copied execution sources,
source_manifest.json, source_boundary.json, status.json, result.json,
complete output tensor files, and a seal. Public additionally has complete raw
wire payloads, forward_worker.json (root/input/materializer observations and
cache probe), worker_trace.json, client/worker logs, post-serialization client
memory, and the instrumented ledger or explicitly lean raw observations.
Sources include the common guard and parent __init__.py, runtime and reused
qualified helpers; they exclude the independently mutable switching lane and
this lane's reader/tests/handoff. The reader captures its own source separately.

## Plan cache

PlanCacheProbe calls the unchanged MetaSimulator.get_plan and
_simulate_on_meta, changing only its harness construction capacity to 0 or
1000. It records configured capacity separately from occupancy, all real
hits/misses/evictions, successful/failed estimator calls and their owner/timing,
and equality of the resulting plan summary with the live
HybridExecutor.ExecutionMetrics.plan_summary consumer. That consumer is
observability only; neither admission work nor model execution is bypassed.

The default pilot must exhibit a real hit, a successful initial estimator and
consumed plans before a cache benefit can be considered. After that gate, main
may run the bounded public capacity0 counterpart using a new scope with only
the cache capacity changed. The prior native/reference artifacts can be reused:
they do not invoke MetaSimulator, and the reader requires unchanged stage,
mode, model/input/placement/resource profile, source and device. Their actual
different scopes remain preserved.

Add --cache-disabled-public ZERO_CAPTURE --cache-disabled-public-guard
ZERO_GUARD_STATUS_JSON to the reader command. It independently qualifies the
zero public outputs/guard, then requires hits to correspond exactly to avoided
successful estimator calls and identical returned plans. Failed estimators,
no hits or unconsumed plans produce an unqualified cache result, not a fabricated
zero-cost benefit. No plan-driven allocation/no-OOM or latency benefit is claimed.
If the GPU gate blocks, the existing CPU tests establish only the tiny-module
construction/invocation control, not actual-model ablation performance.

## Focused validation and remaining gates

At initial producer freeze, the three focused files passed 66 tests in 7.07
seconds, with CUDA hidden, Python -B, importlib loading and pytest cache disabled. That invocation
started at 2026-09-10 01:42:01 UTC and completed at approximately 01:42:09 UTC.
An earlier 66-test attempt passed 65 and failed one test injection because a
validated ledger prefix is immutable. Copying that prefix before corrupting it
fixed the test; no producer, reader criterion or recorded GPU data changed.

After the GPT2 tied-weight reader correction, the same focused files pass
83 tests in 8.47 seconds (2026-09-10 02:30:10 to approximately 02:30:19 UTC).
The immediately preceding attempt at 02:29:35 to approximately 02:29:44 UTC
passed 69 and failed 14 new fixture constructions because the buffer metadata
already supplied a `name` field; the correction was test-only. These checks
overlapped main's qualification-only native controls, not lean timing roles.
The added tests distinguish named setup bytes from unique retirement bytes,
exercise complete GPT2 control evidence, and reject untied/foreign/partial
aliases, missing/duplicate/gapped allocations, the wrong tied span, incorrect
unique byte totals, shared retired host storage and a false turnover receipt.
Producer protocol/service hashes stayed unchanged throughout this correction.

~~~text
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m pytest -q \
  -p no:cacheprovider --import-mode=importlib \
  OSDI_Evaluation/resubmission_replay/campaign_readiness/forward/test_protocol.py \
  OSDI_Evaluation/resubmission_replay/campaign_readiness/forward/test_service.py \
  OSDI_Evaluation/resubmission_replay/campaign_readiness/forward/test_reduce.py
~~~

Tests use distinct 4-MiB weakrefable raw payloads and 2/4-MiB CPU outputs over
seven requests; retaining a raw-reply list is detected. The real CPU
MetaSimulator estimator performs three successful calls at capacity0 versus
one successful call/two hits at capacity1000; forced failures never cache.
Other controls mutate model-specific complete logits, masks, positions,
defaults, phase/order/owner/revision, missing/duplicate replies, failed execution
and close, unknown memory, copied-prefix counts/directions/timestamps,
wire payload bytes/EOF, finite timing and plan-consumer/invocation evidence.
Temporary adapters restore even when the inherited worker startup raises.

Remaining gates are main's independent acceptance of the current GPT2 control, actual retained/lean
qualification for each selected model, independent reduction of every capture,
and the optional actual capacity0 counterpart. R9-AI closed actual Llama/Phi
functional qualification, not these new retained timing modes. H100/L4 and the
publication 100/1000 campaign remain separate work. An unfavorable qualified
pilot remains a valid completed experiment.

## Main-owned execution closure

Main subsequently accepted all three actual instrumented controls (8/8 each),
all three lean default pilots (20/20 each), and all three additional actual
cache0 comparisons (20/20 checks on each disabled public pairing). The corrected
reader above was independently reviewed; GPU producer/source remained unchanged.
See `../../RESULTS_R9AJ_20260910.md` and `../../R9AJ_CUSTODY_20260910.json` for
the complete evidence, timing limits and preservation index. Avoided estimator
invocations are established; latency/allocation benefit is not. The original
failed GPT2 reduction is preserved. These local A40 pilots do not close H100/L4
qualification or publication repetitions.
