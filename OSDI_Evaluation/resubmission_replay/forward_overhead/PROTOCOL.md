# R9-AC: bounded original forward-overhead readiness

September 22 replay revision: schema /2 explicitly uses model-v1, V1 ownership
and serialized execution. Each fresh request owner uses epoch 1 for execution
and close. The evaluator accepts the current owned response receiver without
re-decoding/copying its payload. Historical /1 captures remain attached to their
captured evaluator. Model, inputs, numerical equality and endpoint are unchanged.

This is a new configured-resident GPT-2/A40 readiness point for the original
forward-overhead axis, not the old H100 result or a 1,000-call campaign.
`protocol.py` freezes the complete 128-token vector, pinned GPT-2 revision,
FP16/eager/batch-one precision, and raw **all-position** `[1,128,50257]` logits
on CPU. The explicit vector is a newly declared fixture, not a recovered cloud
invocation. Generation is disabled and no tokens/second figure is produced.

Both arms retain one ordinary eval model. Both use `no_grad`, the checkpoint's
`use_cache=True`, no mask, and no incoming KV. Each public request has a fresh
owner and an observed successful close. The native arm releases its output KV
after its CPU-logit endpoint; it does not copy KV to CPU. Production's existing
materializer similarly preserves KV on the worker. The observer inventories
each output tensor's actual before/after placement so that logits/KV/other
materialization is distinguished, rather than imposing artificial KV movement
on the comparator.

The client is the real GPU-free ghost client and `manager.execute_model` call
used by `DjinnPublicPathArm.forward_logits`. That arm's existing CLI only saves
the last position, so this new client additionally preserves the complete
decoded wire response and full received tensor. It does not change that arm,
the runtime, the submitted paper, or old evidence.

Registration/loading is setup. Each arm then has two warmups and three measured
observations. The native arm performs two further independent ordinary full
forwards **after** the measured window for the exact numerical oracle, avoiding
extra oracle warmups before its measured calls. All positions of all outputs
must agree, finite and FP16, at fixed `atol=rtol=0`; a discrepancy fails readiness
and is not permission to widen tolerance.

The common completed-work endpoint is CPU input to complete CPU logits. Native
input transfer, root forward, CPU output materialization and close are separate.
Public client-complete response includes the real request/response wire and
decoding; explicit session close is separate. Diagnostic worker hooks record
one root model call, actual input shape and output shape/dtype, host issuance,
and CUDA-event stream intervals for forward and materialization. Events are
read only after the production completion fence; the observer adds no per-call
blocking fence. These elapsed intervals include CPU launch gaps and are not a
kernel-busy-time profiler. Existing `timing_breakdown.execution` is preserved as
host issuance, not renamed completed GPU compute. Disk artifacts and metadata
observation occur outside the timed completed-response interval.

Turnover is disabled, the ordinary ring threshold is fixed at 0.8, and Text is
explicitly capped at 1 GiB. This is a **configured resident-forward profile**,
not a claim about unconfigured/default resource use. Actual placement, dtype,
attention, model instance reuse, process RSS and CUDA allocated/reserved peaks
are observed. The 8-GiB host gate is per-worker observed high-water, neither an
OS-enforced limit nor worker-plus-client aggregate memory. No ring performance
claim follows. No causal generation/forward inference may be made by dividing
this point by R9-AB's different G50 input and placement profile.

All acquisition needs main's external GPU-exclusivity guard and explicit launch
flag. That guard does not establish exclusive use of the host's CPU/RAM.
Dry-run and all helper tests require no GPU, downloads, or old-artifact
writes. Captures start in fresh directories, copy exact sources and checkpoints'
identity (not their weights), preserve failures and full outputs, verify source
boundaries, then seal. A fixed `source_inventory.json` pins the required 287
runtime source paths; the acquisition driver, protocol, reducer, test and source
inventory are also mandatory. Empty or partially declared source lists refuse.
Independent reduction checks actual raw outputs,
completed wire replies, one-forward counts, timing ordering and cleanup; close
ACKs must identify the requested owner, and all 24 KV leaves must have exact
names, `[1,12,128,64]` FP16 shape/dtype and 196,608 bytes apiece. Its
mutation tests must reject altered non-final positions and missing numerical
outputs as well as wrong IDs, missing/duplicate rows, contradictory wire
records, generation, extra model calls, dtype drift, missing resources and
source drift. Passing these controls establishes discrimination for those
mutations, not completeness.
