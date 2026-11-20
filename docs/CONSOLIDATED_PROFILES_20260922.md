# Consolidated deployment contracts (September 22, 2026)

This describes the deployed profile contracts. The current isolated selected-C1
qualification is summarized below and in the current status; it does not silently
replace the canonical runtime. The September implementation packet's qualification and
remaining limitations are recorded in
[the implementation review](../artifacts/consolidation_implementation_20260922/REVIEW.md).
Current engineering work is in [the implementation plan](DJINN_IMPLEMENTATION_PLAN.md).
The [component dispositions](../artifacts/consolidation_implementation_20260922/ROUTE_DISPOSITIONS.md)
record the separate compatibility boundaries.

## Public framework boundary

```python
import torch
from djinn import RemoteTensorSession, RemoteTensorPlan

with RemoteTensorSession("127.0.0.1:5556",
                         expected_profile="managed-tensor-v1") as session:
    value = session.tensor(torch.arange(8, dtype=torch.float32))
    result = value + value
    assert torch.equal(result.materialize(), torch.arange(8) * 2)
```

These are lazy aliases to the existing implementations, not new handle owners.
Clients require CPU-capable PyTorch; importing the API does not initialize CUDA
or import worker modules. Explicit supported tensor regions, immutable sharing,
private mutation, owned observations and park/restore retain their existing
contracts. No autograd, implicit replay or general transparent-PyTorch claim.

Start the normal CUDA-free supervisor and private GPU child:

```bash
python -m djinn.server --host 127.0.0.1 --port 5556 --profile managed-tensor-v1
```

`--profile` also accepts `model-v1` and `compatibility`. The default remains
`compatibility`; `DJINN_DEPLOYMENT_PROFILE` selects its default from the environment.
Named profiles supply V1/serialization defaults and reject explicit conflicting
settings. They do not enable FX, change allocation policy or introduce scheduling.
They refuse cohort batching until that combination has independent qualification.
Use an isolated experiment network or existing SSH forwarding for remote access.

| Profile | Public routes | Disposition of other routes |
|---|---|---|
| managed-tensor-v1 | REMOTE_TENSOR, dedicated REMOTE_TENSOR_RENEW, GET_CAPABILITIES, RESOURCE_REPORT | Refused before payload decoding and worker effects. Close uses authenticated remote close. |
| model-v1 | Canonical complete/ghost registration, synchronous EXECUTE_MODEL, query/control lifetime routes, capabilities and inventory | Remote tensors, legacy warmup/INIT_MODEL, state programs, subgraphs and stage/breakpoint routes refused. Chunked ingress remains explicitly refused. |
| compatibility | Historical multi-protocol dispatch with existing opt-in flags | Existing V1 refusals and retained-body admission refusals remain. This is not a promise that legacy routes have managed tensor guarantees. |

`INIT_MODEL` still targets the legacy model owner, and standalone warmup does not
have the selected execution guard; neither belongs in the new model profile.
Their historical compatibility handlers remain available. Model QoS does not
cover remote operators. GPU execution is serialized; delivery may overlap.

## Negotiation and limits

Maintenance, KV inspection and close consult existing owners without allocating
an absent KV manager, swap pool, persistent-state store, activity tracker or VMU.
A busy pool snapshot defers reconciliation and makes the KV audit explicitly
unknown/unhealthy; it cannot authorize lost-state cleanup. Existing public
retirement can still wait on its pool lock. Actual offload/restore initialization
and explicit compatibility owners retain their previous contracts.

The default managed-tensor startup/close path is A40 checked with two independent
CPU-only clients and actual CUDA tensors. See the
[startup resource report](/home/anna_yoon/Djinn_transactional_private/20261101_startup_resource/REVIEW.md).
This does not qualify every optional legacy initializer or an all-model memory bound.

GET_CAPABILITIES now includes `deployment_profile` with schema
`djinn.deployment-profile/1`. The manifest classifies every wire opcode and lists
remote subschema versions, the admitted operator set, private group writes,
retained-byte/handle limits, executor mode, executable-cache availability,
`observe_many` support and temporary-budget eligibility. `observe_many` requires
FX plus an enabled cache and a previously certified guarded executable.
Temporary allowance is a configured ceiling, usable only by its existing eligible
FX read-only contract. Manifest fields do not grant authority to bypass admission.

A remote OPEN includes the same manifest. Supplying `expected_profile` asks the
worker to check that name before creating any runtime/session state. It adds no
extra RPC. New clients without an explicit requirement retain the old-worker
one-OPEN handshake; old clients can ignore the added fields. An explicitly pinned
client rejects an old worker without the manifest. Such an old worker can have
created an empty session before rejection; its existing lease bounds retention.
No data upload or automatic replay follows.

Named-profile flags and limits are frozen at startup. Configuration drift is a
refusal, not permission to change the authority model of a live session. Existing
session IDs remain bound to one protocol and one exact incarnation. Client name
negotiation does not replace token/version/lease/outcome validation.

## Managed completion, cancellation and resource scope

The following clarifies the managed-tensor route as reviewed on October 31;
it does not extend the model or compatibility contracts. STARTED requests retain
exact resource custody across soft lease expiry. Hard close prevents new
admission and revokes uncommitted publication; request deadline/revocation also
removes publication authority. Already-started private preparation, copies and
computation may continue before their mandatory completion join. There is no
promise that revocation prevents every subsequent kernel launch. Confirmed close
acknowledges session cleanup under the close contract, rather than merely
client-side disposal. Independently retained output-delivery owners may remain
until their delivery or abort completes.

Admission authority, client exchange, response writing and cleanup have different
time boundaries. The managed request authority deadline is admission plus 30
seconds; the client's configurable exchange timeout defaults to 30 seconds.
Response writing has its own total 60-second deadline. These deadlines do not
make issued GPU work interruptible or bound drain duration. A nonreturning GPU
fence remains owned and is reported by the watchdog. A failed terminal
synchronization leaves completion unknown and requires quarantine/replacement;
an operator error with successfully joined work permits ordinary cleanup.
A lost or timed-out response can follow a
committed operation: the client fences dependent work instead of replaying it.
Successful socket drain is not proof that the client received/decoded the output.
The earlier slow-consumer experiment timed out. The later D1 gate qualified exact
16-MiB receipt after a fixed pause, independent control responsiveness and ledger
cleanup locally and over na1 SSH forwarding; it does not establish throughput or
graceful shutdown. D3's CPU disconnect cut observed four response frames still
allocated at an immediate cleanup sample despite zero supervisor budget counters.
The later native qualification repaired the terminal handler's payload references
and proved retirement on its tested reset path while preserving the native
exception and traceback. This does not establish every helper/foreign-transport
lifetime or a physical process-memory bound; admission accounting is unchanged.
See the current plan for source identities and separate gate scopes.

The November 1 FIN investigation identified another response owner in native
asyncio's send-error traceback. The isolated two-file candidate expires only its
own verified native borrow and preserves native diagnostics and foreign/caller
views. It now passes selected device C1 in a separate fresh eight-cell A40 stage,
plus native controls, 133 private CPU cases and eight composed CPU cells. Each
composed stage records 51 full 1-MiB output identities. In the A40 stage, F0–F8 are selected device
histories; F9 remains explicit shared CPU generation proof. These results do not
extend supported profiles, create a universal physical-memory bound or qualify
unsupported/foreign borrowing paths. At that packet's close all 334 canonical
runtime Python files matched the baseline; its inconclusive screen did not permit
transport-candidate retention.

The exact CPU-qualified replacement evaluator monitor is bound by source hash
and actual origin. Successful cells require complete census/known cleanup and
no unknown candidates, issues, signals or survivors; failed observation cannot
be converted into success by empty tracked inventory. The earlier stopped A40
campaign and unidentified PID1679424 remain historical unresolved evidence.
The fresh eight-cell gate does not retrospectively explain that denial.

F8 completed a safe native join of real pending CUDA work before injecting
completion uncertainty. It qualifies quarantine and process replacement, not
driver-hang or nonreturning-kernel recovery.

The final healthy-TCP screen is **inconclusive**. Its four baseline 16-KiB
jobs passed exact-output and ownership checks but failed the unchanged
stationarity limit before candidate timing. No runtime/test/monitor was retained;
all 334 canonical runtime Python files remained at that baseline. Separately frozen
harness corrections for launch-port sanitation and genuine namespace recording
passed six provenance controls, two real import censuses and four exact-response
smokes. The earlier failed harness stages remain preserved. No C2, application
benefit or performance-equivalence claim follows. Exact sources and evidence:
[decision packet](/home/anna_yoon/Djinn_transactional_private/20261101_monitor_device/DECISION.json).

Retained, temporary, parked-host and output allowances cover their stated
participating owners. They are not whole-process VRAM/RSS or pinned-memory caps.
The separate host-payload ledger has no global limit unless
`DJINN_HOST_PAYLOAD_LIMIT_BYTES` is configured; that setting does not replace the
other envelopes or cover excluded library/process allocations. Worker output,
supervisor framing and client receive allocations must be counted separately in
physical comparisons. Segmented replies retain owned CPU snapshots, while the
supervisor assembles a complete outgoing frame; end-to-end zero-copy is not
claimed. Physical HBM preflight is a check, not a reservation or a universal
prediction of workspace/external GPU use.

## Latest selected service study and physical scope

The subsequent C2/C3 study used the isolated C1-qualified backend source through
clean launchers. Its four A40 pilots produced exact outputs and clean participating
closure, but no common fixed warmup passed; no paired cost comparison was run.
C3 found no demonstrated program-specific lifetime-code advantage in the frozen
changes. The optional common-certificate callable was CPU-tested only. These
results add no deployed capability or canonical runtime promotion. See the
[decision packet](/home/anna_yoon/Djinn_transactional_private/20261101_c2_c3/DECISION.json).

Participating allowances do not describe the complete worker footprint. In both
Djinn pilots, Torch still reported about 21.23 GiB allocated after managed park
and confirmed client closure; the control reported zero allocated and 4 MiB
reserved. A source path through periodic KV cleanup can construct HostSwapPool,
then an eagerly backed VMU, even on the named tensor route. This path is consistent
with the observation; the study did not capture allocation stacks or prove the
exact owner or any timing effect. Zero managed charges cannot support a claim
that the entire worker has relinquished GPU memory. Worker exit returned all
four acquisitions to the saved 1-MiB/no-owner baseline.

## Registration, reuse and package boundaries

Complete binary and retained direct chunk producers now share one concrete-state
validation/publication helper into ModelCacheV23. Ring/streaming placement remains
that owner's strategy. Returned errors and exceptions preserve staged upload data;
conflicting chunks, identity changes, duplicate names and changed retry contents
fail closed. Public chunked TCP still refuses uploads: retained-body admission is
not implemented, so a direct-handler test is not a public chunking qualification.

HybridExecutor no longer retains a second model cache or treats Python object
identity as a permanent placement lease. OptimizationExecutor does not substitute
model-ID-only cached TensorRT code for the current request. Historical public
compilation helpers now explicitly report unsupported experimental execution;
diagnostic helpers resolve their real implementations. Current tensor-free
managed FX executables and working experimental staged capsule adapters remain.

Allocator-budget and CPU/generation observation mechanics live in `djinn.server`.
Evaluator modules reexport those exact implementations; campaign orchestration
remains external. Ordinary execution has no new profiling or CUDA synchronization.

Package version is read from `djinn.__version__` (0.2.0), with Python >=3.11
required by the runtime APIs. The qualified environment is the existing Python
3.11/A40 replay environment, torch 2.8.0+cu128 and transformers 4.44.2; see
[direct dependency pins](../requirements/replay-py311-cu128.txt). Declared package
ranges are not a qualification of every supported version. Isolated-wheel checks
reuse those installed dependencies and do not prove a fresh dependency solve.

## Qualification and boundaries

Preserve the exact source packet and evidence manifest, not HEAD alone. The
working tree contains earlier uncommitted work. The current packet adds targeted
regressions, a combined CPU roster, GPU-visible controls, installed-package checks
and public supervisor/client/worker tests. Each result names its source.

Compatibility and experimental components remain explicit; broad server splitting,
automatic placement, fair scheduling, arbitrary training, direct borrowed-model
handles and cross-worker durability are separate design work. Consolidation does
not overturn the failed near-central application performance gate or the negative
parking opportunity screens. The new short A40 comparison is a regression check,
not evidence of an application-specific capacity advantage.
