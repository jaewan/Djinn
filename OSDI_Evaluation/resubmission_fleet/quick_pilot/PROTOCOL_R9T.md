# R9-T — fast diagnostic decision packet

Selected September9 after the owner requested fast work with parallel agents
and explicitly said full campaigns/multiple trials are unnecessary now.
This supersedes the next-work scale, not R9-S's failed monitoring statuses or
its frozen numerical rule. No pressure_v3 or comparative headline is selected.

## Boundaries

New helpers/tests only in this directory plus master-plan/result records.
No serving runtime edits, package/model upgrades, commits, cloud or manuscript.
Preserve all existing captures and unrelated dirty work. Main alone schedules
exclusive GPU work; parallel agents do CPU implementation/source review.

## T1: measurement lifecycle

Replace no historical launcher. Prepare a new diagnostic launcher with shared
absolute monotonic timestamps, asynchronous bounded census query, independent
host/overall time fuses, foreign-process rejection, identity-checked cleanup,
query failure/exit observations and child-emitted lifecycle markers. Unknown
census remains unknown and invalidates acquisition. Retain the5-second census
bound and96GiB/8GiB host ceiling/floor. Never infer descendant returncodes.

CPU injection must distinguish success, query timeout, unknown/final census,
foreign use, host ceiling, driver exit and cleanup; a blocked diagnostic must
not block other safety checks. Then one GPU teardown diagnostic: allocate one
small device tensor and80 pinned host images totaling37,585,551,360 bytes (the
observed R9-S parking footprint), initialize those images, synchronize, release
references and exit. Emit markers before/after allocation, release and worker
body completion. This isolates pinned-storage/context teardown without model
execution, not application serving. No automatic repeat. A diagnostic timeout
is retained as a failure and can localize a phase, not certify a root cause.

## T2: conditional single-pass projection/workspace pilot

After T1 CPU safety qualification and a usable monitored GPU observation, run
one fresh Qwen2.5-7B-Instruct process at the existing pinned revision and fp16
SDPA stack. Use original8K workload cases0 and78 (the known numerical boundary,
deliberately not a blind test). Warmup is separate. Run ordinary then candidate
for case0; candidate then ordinary for case78. This is one exploratory pair per
case, not replication/statistical evidence. No baseline or80-session matrix.

Call the actual production generation loop. A scoped exact-Qwen adapter may
slice only the vocabulary head's input; the decoder/cache and ordinary forward
outside that scope stay unchanged. Bypass optimization for G=1 and stopping-on-
EOS to preserve their existing full-prefix returned-logit contract. CPU tests
exercise those bypasses, G=2, pending+tool continuation, failure cleanup and
ordinary forward restoration before GPU work.

Record each visit's CUDA-event interval, synchronized host wall, initial/live/
peak allocated and reserved bytes, generated IDs, pending suffix, actual KV
length, every step's final-position vocabulary vector, and final returned shape.
Tensor saving/hashing is outside measured execution. These are diagnostic loop
measurements, not service/RPC latency or a capacity ceiling. Run each arm with
its own history. Exact candidate/ordinary IDs and vectors are checked, not
assumed: changing GEMM shape can change rounding. Every delivered final vector
and token must match independent cached-native evidence. An internal first-step
vector difference alone is diagnostic, not an extra API requirement. Bind matching tokens/causal
prefixes to existing independently qualified R9-S FP32 scores; if histories
diverge, do not silently reuse those scores or change0.05nats. Stop at a numerical
gap and record it rather than scheduling a full new oracle campaign by default.

Test the actual reservation controller on CPU with measured workspace values
and mocked physical free bytes: unchanged margins, coarse-phase attribution,
unsafe low-headroom refusal. A hypothetical admission improvement is not an
observed80-session capacity result. Actual physical reuse after final tensor
release is separately probed on GPU under the measured headroom; allocator
reserved bytes alone cannot establish a leak or usable headroom.

## Decision

Use these pilots to decide whether a narrow runtime optimization/requalification
is worth selecting, not to claim a paper win or retire the competent baseline.
No synthetic timing score, matched-resource ratio, sustained density, task
quality or C3 benefit is manufactured. Original80 mechanics remain established;
overall NARROW remains until a consequential comparative benefit is demonstrated.

## Explicit control selected after T1, before further acquisition

The80-image diagnostic reproduced a5.038-second census timeout with no model
execution. Body completion at20.628s and sealing at20.703s precede the failed
query starting24.309s; the driver subsequently exits0 and final census is empty.
This localizes the reproduced failure to process teardown after reference
release, not a serving request. It does not prove the specific driver routine.

Select exactly one one-image (469,819,392B) control with otherwise identical
allocation/context/lifecycle and monitor policy, after fresh CPU source binding.
This changes footprint to test the suspected dependency; it is not an80-image
retry or a replacement PASS. If clean, it may gate the single-model projection
pilot, which does not create the large pinned pool. Large-pool monitor/campaign
qualification remains unresolved; no pressure campaign follows. If this control
also fails, stop GPU work. Keep the5-second deadline and all safety fuses.
