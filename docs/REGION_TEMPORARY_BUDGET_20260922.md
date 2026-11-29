# Negotiated temporary backing for read-only regions

2026-09-22. This document records the implemented budget contract. It extends
the existing serialized region route; it adds no allocator, scheduler, compiler
backend, GPU concurrency, implicit retry or state recomputation. The measured
motivation and preserved original-profile refusal are in the
[budget decision record](/home/anna_yoon/Djinn_document_cleanup_20261030/before-repo/docs/REGION_BUDGET_PROFILE_DECISION_20260922.md).
Source-specific GPU acquisition and performance conclusions belong to their
frozen reports and [current status](DJINN_CURRENT_STATUS.md), not to this
implementation description.

## Configuration and negotiation

| Setting or API | Meaning and bounds |
|---|---|
| `DJINN_REMOTE_REGION_TEMPORARY_BYTES` | Worker ceiling for the separately negotiated temporary allowance. Defaults to `0`, disabling this extension. Integer bytes from `0` through `1,073,741,824` (1 GiB). |
| `RemoteTensorRuntime(..., region_temporary_bytes=None)` | `None` reads that bounded environment setting. An explicit integer uses the same bounds; `0` disables the extension. Boolean and non-integer API values are rejected. |
| `RemoteTensorSession(..., region_temporary_bytes=0)` | Explicit per-session request. Defaults to the historical combined quota. A positive integer requests that exact allowance, bounded by the worker ceiling. |
| `DJINN_REMOTE_REGION_EXECUTOR=fx` | Required on the worker for positive temporary-budget negotiation. The executor default remains `off`. |
| `DJINN_REMOTE_TENSOR_MAX_BYTES` | Existing retained-state and wire profile, unchanged: default 16 MiB, configurable from 16 MiB through 512 MiB. |
| `DJINN_REMOTE_TENSOR_WORKER_BYTES` | Existing independent aggregate worker limit. Its default remains four times `max_bytes`. The temporary setting does not increase it. |
| `DJINN_REMOTE_TENSOR_HOST_BYTES` | Existing parked-backing host capacity, independently configured; its default remains four times `max_bytes`. The temporary setting does not increase this or the separate host-output admission budget. |

A positive client request includes `region_budget_schema` equal to
`djinn.remote-region-budget/1` and `region_temporary_bytes` in `OPEN`. Before
admitting the session, the worker validates the exact schema, integer bounds,
configured ceiling and enabled FX executor. It records the requested amount on
that session. `OPEN` returns `region_budget_schema` and the exact negotiated
`region_temporary_bytes`; the client exposes both as properties. The worker may
have a larger configured ceiling, but it does not silently grant that larger
amount to the session. `expected_max_bytes` retains its existing independent
negotiation role.

For example, a deployment can select a 512 MiB retained/wire profile, a 512 MiB
temporary ceiling and a 1 GiB worker limit. Its client opts in with:

```python
with RemoteTensorSession(
    address,
    expected_max_bytes=512 * 1024**2,
    region_temporary_bytes=512 * 1024**2,
) as session:
    ...
```

This example declares logical entitlements. It does not guarantee that a region
fits the worker limit or actual available device memory. The separate physical
pressure envelope and reserve must still be selected and qualified.

Implementation:
[configuration and hard bounds](../djinn/core/remote_tensor_contract.py),
[schema](../djinn/core/remote_tensor_region.py),
[worker negotiation](../djinn/server/remote_tensor_runtime.py) and
[client negotiation](../djinn/frontend/core/remote_tensor_rpc.py).

## Scope and admission equations

Only a session with a positive negotiated allowance can use the separate
temporary budget. It applies to admitted read-only FX regions, including their
cold interpreted certification, warm `run`/`observe`, and already-certified
`observe_many`. Before granting that mode to a cold region, the worker resolves
every admitted operator's exact schema and checks that none writes through an
argument. FX lowering uses the same effect check. A functional region that
mutates a newly allocated private temporary retains the historical quota for
the whole region, including its read-only prefix. Ordinary groups, phase,
eager operations, upload and shared attach retain their existing admission.
Client-supplied request fields cannot grant the internal temporary-budget mode.

For an eligible invocation, let:

- `B` be the existing session `max_bytes`.
- `T` be that session's negotiated temporary allowance.
- `P` be its complete original public backing, with aliases deduplicated.
- `L` be live additional private backing already produced within the request.
- `A` be the next admitted allocation requirement.

Admission requires `P <= B` and `L + A <= T`, together with the existing handle
limit. `T` bounds additional backing; it is not a total working-set ceiling, and
unused retained entitlement is not added to `T`. Shared immutable model backing
is included in each attached session's `P` even though the worker owns only one
physical copy. Parked ownership still consumes retained entitlement.

With no opt-in, admission remains `P + L + A <= B`. An enabled worker therefore
does not change default-client behavior, and a cached executable does not carry
another session's entitlement.

The independent aggregate check also remains in force. It counts the worker's
unique original retained backing, including resident and parked state, plus
the request's live additional backing and upcoming physical allocation. Shared
backing counts once across owners in that aggregate. An otherwise valid
temporary allowance can therefore still receive `remote tensor worker quota`.
There is no global persistent reservation of `T`; existing GPU serialization
excludes other participating tensor execution and placement while the request
owns this temporary overlap.

Implementation: [`RemoteTensorRuntime._budget`](../djinn/server/remote_tensor_runtime.py),
[region preparation](../djinn/server/remote_tensor_groups.py) and
[shared read-only admission](../djinn/server/remote_region_executor.py).

## Cold certification and persistent publication

Cold execution still prepares and admits each node before launching it. Both
its static tensor-allocation bound and the actual live additional backing
contribute to the certified peak; a small observed result cannot erase a larger
conservative static requirement. Every node retains its device-allocation
preflight. The larger allowance does not mean the complete cold region was
resource-admitted before its first node.

Consequently, an early node can fit and execute while a later node exceeds the
temporary or worker quota. With known completion, the existing joined failure
path discards the private shadow, preserves authoritative handles and versions,
and reports an uncommitted refusal. Work already spent is not rolled back or
implicitly retried. A failed certification does not promise a reusable
executable. Completion uncertainty follows quarantine rules below.

`run` retains only declared exports. Before installing the completed public
handle table, the existing publication-custody path checks its complete unique
backing against `max_bytes` and checks the handle limit. This includes all
previously owned backing and all newly exported backing. Sibling views count
once by storage, and an input-backed export adds no duplicate storage charge.
A tiny view of a large new allocation retains the entire allocation; its small
logical shape does not permit oversized persistent publication. This check
applies after both cold and warm execution. A refused export leaves existing
owners intact, although completed work and successful certification may already
have occurred.

`observe` publishes no persistent result handles. Its private output backing
remains owned through known execution completion and admitted snapshot copying.
It may use a large temporary allocation to produce a small observation without
retaining that allocation in the session.

Implementation: [cold execution and final group publication](../djinn/server/remote_tensor_groups.py),
[`_retained_budget` and observation lifetime](../djinn/server/remote_tensor_runtime.py).

## Multiple invocations, wire and host ownership

`observe_many` continues to accept at most eight bindings of an already
cold-certified executable. It executes them sequentially within one request,
GPU exclusion interval and terminal completion boundary. It does not certify a
cache miss or retry a failed invocation.

For `n` invocations, temporary admission is the certified single-invocation
peak plus `(n - 1)` times the certified unique additional backing retained by
one invocation's exported outputs. The current peak already includes its own
outputs. Prior sibling aliases count once; input-backed exports are excluded
because their storage is already owned. Earlier invocation results stay live
through the terminal snapshot. Thus logical observation bytes cannot substitute
for the full backing retained by an exported view. The aggregate worker check
receives the same overlap charge.

The temporary allowance does not enlarge any upload or response payload limit.
The trusted total observation size must fit `max_bytes`; `observe_many` checks
its client size hint against certified observation bytes before executing.
Existing bounded response metadata, supervisor framing/admission and delivery
ownership remain unchanged. Existing host admission owns snapshot and transport
charges through delivery or abandonment, and parked backing keeps its separate
host charge. These limits are not bounds on total process RSS. A host-output
refusal can occur after completed GPU work without publishing persistent results.

Implementation: [`prepare_observe_many`](../djinn/server/remote_tensor_groups.py),
[snapshot/output admission](../djinn/server/remote_tensor_runtime.py),
[wire response bounds](../djinn/core/remote_tensor_contract.py) and
[supervisor delivery admission](../djinn/server/worker_supervisor.py).

## Physical admission, placement and uncertain completion

The allowance is a logical tensor-backing bound. It is not an allocator
reservation, an exact library-workspace bound or a total-device-memory bound.
Actual free-memory preflight and its configured safety/workspace margin remain
mandatory. Cold nodes and warm invocations still perform their physical checks;
in `observe_many`, previously produced outputs remain allocated while the next
invocation performs preflight. Other processes can change free device memory.

Dependency restoration remains under the existing exact lease, GPU exclusion,
placement authority and joined-copy checks. Rebinding restored backing does not
change the session's negotiated allowance or authorize restoring unrelated
dependencies. A later execution refusal can leave a successfully completed
restore resident; publication and placement outcomes retain their existing
separate meanings.

Cancellation still joins launched work before releasing custody or temporary
backing. If execution or snapshot completion is unknown, the existing quarantine
retains the request hold, nested results and any output charge. The worker
requires restart and ordinary close cannot reclaim backing whose completion is
unknown. The new allowance provides no exception to this rule and no replay
authorization after ambiguous delivery.

Implementation: [device preflight](../djinn/server/gpu_reservation.py),
[dependency restoration](../djinn/server/remote_tensor_residency.py),
[completion authority](../djinn/server/completion_safe_launch.py) and
[runtime outcome/quarantine handling](../djinn/server/remote_tensor_runtime.py).

## Compatibility and validation

A default client sends no temporary-budget extension fields and accepts an
older worker that omits the corresponding response fields. A positive request
fails closed if the worker omits or changes the schema/amount, or returns a
non-integer amount, including a boolean. An unsolicited positive grant to a
default client is also rejected.

If an incompatible peer commits `OPEN` but returns an incompatible echo, the
client constructor fails before registering renewal or launching tensor work.
The peer can retain an empty session until its normal lease timeout reclaims
it. This bounded compatibility failure does not trigger automatic close or
retry; callers should not interpret constructor failure as proof that no server
session was created. A new worker's own invalid-profile checks occur before
session admission.

The focused CPU controls use real framed RPC and small byte limits to exercise
the actual authority without model-sized allocations:

| Controls | Evidence |
|---|---|
| Bounded configuration, unchanged defaults, exact cold/warm temporary peak, default-client cache reuse, eager/private-write exclusions and small retained exports | [test_remote_tensor_region_budget.py](../tests/test_remote_tensor_region_budget.py) |
| Cold/warm oversized view refusal, sibling/input alias retention, exact multi-invocation overlap, unrelated owner worker pressure, shared restore after publisher close and mandatory physical/host refusal | [test_remote_tensor_region_budget_review.py](../tests/test_remote_tensor_region_budget_review.py) |
| Missing/malformed negotiation, old-worker default compatibility, conservative static bounds, opt-in unknown-completion quarantine and joined cancellation | [independent budget review controls](../tests/test_remote_tensor_region_budget_review.py), reusing the [multi-invocation lifetime assertions](../tests/test_remote_tensor_many_lifetime.py) |

The budget controls and affected existing region, RPC, group, capacity and
lifetime suites passed in the implementation review. Counts from overlapping
runs should not be summed. The CPU controls establish these selected contracts;
larger-profile GPU admission, complete application correctness and performance
require their own frozen acquisition records.
