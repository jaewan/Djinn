# Remote tensor phase transaction

## Motivation

The payload pressure campaign showed that a logical idle-client turn crossed
three RPCs: grouped mutation, full materialization and park. GPU serialization
covered each RPC independently. Concurrent clients could therefore restore and
publish mutations, then remain resident while waiting to materialize or park.
At N=4/64 MiB this exhausted device memory; at N=8/128 MiB conservative response
reservations could fail before dispatch.

The selected boundary is framework-level and application-independent. An
explicit `session.phase(output)` captures the same bounded operator group,
materializes one pre-existing owned tensor, and requests terminal park. It does
not understand models, requests, tokens or serving APIs.

## Protocol and ownership

`phase` carries the ordinary group nodes and expected storage versions plus one
existing output handle, its client-observed byte size, and the fixed terminal
placement `park`. The worker verifies that size against authoritative handle
metadata before mutation. Symbolic group
outputs are not materializable in this first profile; supporting them would make
pre-mutation host admission depend on untrusted or not-yet-derived sizes.

The worker performs these steps under one exact request hold and GPU execution
guard:

1. validate authentication, sequence, group, output ownership and terminal park;
2. reserve the complete output-copy/serialization allowance before mutation;
3. restore only group dependencies;
4. execute and fence the staged group;
5. publish the group once under the incarnation guard;
6. copy and fence the selected output to owned CPU backing;
7. park the session and fence placement;
8. construct one outcome carrying group bindings, versions, output and placement.

The mutation is uncommitted until step 5. A refusal before then is safely usable
and never retried automatically. A failure after publication reports a committed
mutation and makes the client ambiguous. Unknown CUDA completion remains subject
to the existing quarantine/restart policy.

The GPU guard ends when the outcome is ready. It is never held across response
serialization or a public socket write. A worker host lease retains the output
charge until internal delivery completes; the supervisor owns its response-budget
charge through client delivery. Phases use their verified output size for
supervisor response admission. Completed
CPU outputs may coexist only while the worker host ledger and supervisor response
ledger can own them. Renewal uses the existing independent control budget; GPU
execution itself remains serialized by the existing execution guard.

## Retained output boundary — October 29 extension

The default above remains `session.phase(output)`, with terminal park and its
existing publish-before-snapshot ordering. A negotiated extension supports:

```python
with session.phase(x, terminal_placement="retain", retire_outputs=True) as phase:
    temporary = x + w
    x.copy_(temporary)
result = phase.materialized
```

This mode restores touched dependencies, executes the private group and takes
an owned CPU snapshot in one completion-safe worker. It publishes once only
after terminal completion. Snapshot failure before publication leaves the
mutation uncommitted; this differs deliberately from the default park mode.
It does not restore unrelated parked state or promise that the whole session
is resident. Idle clients must still explicitly park when appropriate.

`retire_outputs=True` retires all newly captured output symbols at that boundary.
Original handles and aliases survive. New captured wrappers become stale;
wrapper garbage collection is not a remote release protocol. With the default
`False`, newly captured handles remain published and require ordinary release.
Transient group allocations remain conservatively admitted in both modes.
Unknown completion retains private state and accounting in quarantine.

Both retain modes require the advertised `djinn.remote-phase-retain/1` schema.
The client refuses an unsupported worker before capture or sequence use, and
validates the complete outcome and owned snapshot before updating local state.
This extension removes request boundaries; it does not reduce GPU arithmetic,
add concurrent execution or make delivery acknowledgements durable.

## Admission and retirement integration

The selected remote operator route uses the `djinn.remote-call/2` canonical
Device policy before metadata evaluation, including cached regions. Omitted or
`None` Device arguments normalize to the execution tag; raw wire Device literals
are refused. Restart workers when deploying this policy so old process-local
region caches cannot persist across the change.

Each positive restore allocation is admitted against the deduplicated live,
shared and retained-store backing union. This limit measures managed storage
bytes, not whole-process VRAM or allocator/context overhead. Retrying an already
parked placement repairs metadata without an H2D copy. Known-completed private
work retires through the common request path; unknown completion retains owners
and charges. These rules preserve the distinct publication ordering of legacy
park and opt-in retain phases.

## Non-goals and limits

- The phase is opt-in; eager and ordinary group behavior is unchanged.
- It does not create active GPU concurrency or continuous batching. Output
  retention and delivery concurrency are byte-admitted independently of GPU
  execution.
- One selected output is supported. Multiple outputs require an aggregate bound,
  framing contract and evidence before admission.
- A phase has a 30-second request-hold bound in the current runtime. Cohorts whose
  queued service can exceed it require explicit scheduler/deadline design.
- The implementation still pays full materialization and client decode copies.
  The qualified remote-only profile can demand-allocate VMU Text backing; eager
  backing remains the default.

## Required gates

Focused controls cover refusal-before-mutation, exact output, terminal placement,
foreign/no-op rejection, byte-admitted delivery, control-plane responsiveness and
ordinary resume. Hardware qualification compares the unchanged legacy and atomic
paths on identical source and pressure. The existing resident/sparse controls
remain required because an atomic burst pass cannot establish resident density,
cross-host efficiency or broad PyTorch transparency.
