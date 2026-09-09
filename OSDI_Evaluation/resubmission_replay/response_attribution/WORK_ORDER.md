# R9-AH — bounded response attribution and parallel original-roster readiness

Owner authorizes continued work with parallel agents/hardware and focused tests,
not full test-suite passes. Preserve existing dirty work, frozen AF/AG packets,
all earlier results and secrets. No commits, cloud purchase, dependency upgrades
or additional checkpoint downloads are selected in this packet. Runtime changes
require a measured cause and a separately frozen bounded intervention below.

## Ownership and scheduling

- Main: this work order, protocol/runner/integration, local acquisitions,
  scientific acceptance, plan/results and copy-only preservation.
- Public lane: `tracing.py`, `test_tracing.py` only; original-call wrappers.
- Independent lane: `reduce.py`, `test_reduce.py` only; raw-data interpretation.
- Roster lane: new `../original_roster/` preparation/adapters/focused tests and
  isolated na1 jobs. No shared runtime/master/frozen-package edits.

Only narrow relevant CPU tests are required. No broad repository or repeated
full packet gate. Timing runs are scheduled by main on the idle local host,
without concurrent heavy local tests/audits/transfers. na1 may perform CPU work
and separately scheduled bounded tiny functional GPU checks, with the existing
4-GiB own-memory cap,4-GiB driver headroom and no interference with peers.
Shared na1 measurements are not performance ratios.

## First question: where does full-output response cost arise?

R9-AG cut39 identity took2,041ms at the CPU client versus55.66ms reported inside
the executor. This is localization, not proof that every remaining millisecond
is serialization/network cost. The old approximately500ms small-model worker
observation is a separate boundary and must not be relabelled as explained.

First execute one CPU-only component probe using the sealed AG cut39 identity
output and its actual response metadata: complete `[1,2048,32000]` FP32,
262,144,000B. One same-size warmup then one observation. Call the original
`ModelExecutionSerializer.serialize_execute_response`, the existing client's
length-prefixed `frame_payload_sha256`, and original response decoder. No
protocol/precision change or output projection. This probe excludes socket,
server outer-frame construction, model work and any separately enabled server
receipt processing. It cannot itself establish normal-service latency.

Trace only scalar start/end/parent/byte/exception records in bounded memory.
Nested codec spans remain inclusive children, never additional disjoint costs.
Capture original callable identities before tracing, restore exact descriptors
on every exit, and test original delegation/exception/overflow/restoration.
No extra payload copies, content scans, hashes or evidence I/O inside trace spans.
One input, serialized frame and decoded output may live through a round; enforce
the unchanged4-GiB process high-water cap. Persist full frames and decoded
tensors after each round; save failures as failures, not score-based retries.

Independent reduction parses the binary Tensor frame without the producer
decoder, checks exact full FP32 payload/output, ordinary and length-prefixed
digests, selected input/source custody, timing order/nesting and restoration.
Positive-first mutations must discriminate missing/reordered spans, wrong byte
counts, exceptions, corrupted full outputs/frames and un-restored callables.
No statistical significance claim follows from a single observation.

If that probe leaves material cost unexplained, use a fresh named diagnostic
with original server/client callables: completed executor CPU output, handler
completion, packing/serialization, outer frame/write/drain, full receive,
hash/decode and public return. CPU readiness is after the executor completion
event, not nonblocking CPU-copy issuance. Preserve the full endpoint and all
five outputs of one warmup/actualcut39 episode; do not rerun the fullcut matrix.
Use existing actual13B resources, source capture, full-output oracle and guarded
owned cleanup. Diagnostics are instrumented observations, not replacements for
AG's clean pilot. Worker/client spans can overlap and must not be summed.

Select at most one scoped optimization from causal evidence, with focused
regression controls and a fresh common-endpoint comparison. A removed hash/copy
is not automatically an explanation or a speedup. Do not widen resource limits,
weaken baseline implementation or change tensor ownership/precision to obtain
a favorable result. Failure to isolate the cost closes this bounded diagnostic;
it does not block original-roster preparation indefinitely.

## Parallel original-model preparation

Prepare named Llama-2-7B/Phi-2/Mistral switching and forward-overhead scopes,
model-specific parameter/buffer/alias inventories, actual input construction,
precision/cache/mask/output contracts and capable retained-LRU integration.
Inspect checkpoint availability/identity read-only. Unavailable actual models
remain explicitly non-launchable; do not substitute GPT2 vocabulary/budgets.
Tiny synthetic content-addressed fixtures are allowed for plumbing and must
never be represented as upstream checkpoint revisions or actual-model results.

CPU/meta/header checks and bounded tiny normal-service checks on na1 are useful
independent work. Actual-roster performance stays on an idle qualified host.
70B geometry/setup preparation may reuse these tools, but actual70B needs an
adequate host/materialization plan and actual-output oracle; this packet does
not download or claim it. H100/L4 campaign and manuscript remain subsequent.

## Selected intervention after the CPU component observation

The sealed `20260909_r9ah_components_v1` capture and independent audit accept
both complete250-MiB frames/outputs and original-call restoration. The observed
roundtrip is1,871.93ms: serialization780.49ms (including tensor encoding222.19),
client-style hash239.53ms, decoding851.71ms (including owning reconstruction
601.18). Warmup component timings differ substantially; these are two observed
histories, not uncertainty estimates. Comparable scale to the earlier service
gap is not an aligned decomposition of that older request.

Select exactly one intervention: in the single-Tensor response serializer,
assemble unchanged header/metadata/shape/dtype/length/payload using one bytes
join instead of an intermediate bytearray, its bytes conversion and the final
full-payload concatenation. Keep tensor-to-bytes, hash, decoder owning-copy,
server framing, socket policy, precision and all non-Tensor branches unchanged.
Independent CPU frame/output/ownership tests precede a candidate GPU run.

Use fresh explicitly instrumented legacy and candidate captures: one cut39
warmup and one cut39 case each, in that order, with all five outputs held to
owner close and preserved afterward. Record original-call component and service
spans around both variants and compare each full tensor against the independent
AF native oracle. This is one diagnostic pair, not a publication repetition or
an R9-AG clean-pilot admission. Additional wrapper/source identities and expected
instrumentation are explicit; unchanged AG resource/history helpers are reused
without claiming their five-cut, uninstrumented-method gates were rerun.

No speedup is guaranteed or claimed before the resulting common-endpoint data.
If this copy reduction does not help, retain that negative and stop this bounded
optimization branch; do not add another mechanism or change output requirements.
