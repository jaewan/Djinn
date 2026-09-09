# Tensor Process A3 — worker-restart limitation freeze v1

**Date:** 2026-08-21  
**Program:** `ASPLOS_SUBMISSION_PROGRAM_20260821.md` Phase A3  
**Status:** frozen limitation. **Not an implementation. Not a paper result.**

Phase A3 offered two forks: implement worker-restart survival of committed
Data on `PersistentStateStore`, or place the deficit in the paper's first two
pages. This document selects the second fork for this submission cycle.

## Fact

Authoritative Tensor Process Text, per-session Data, receipts, and CUDA graphs
are process-local. A new worker process does not rehydrate them. This is
already recorded in `ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md` and
`RUNTIME_INTERFACE.md`. G4's independent Ray-plus-WAL arm provided
cross-incarnation fencing that this path does not.

`SessionManager` may fence session identity **within** one worker process.
That is not restart survival.

## Decision

Do **not** implement durability, WAL, or generation-crossing rehydrate in this
cycle. A correct implementation is a separate protocol (crash schedules, Text
identity after reload, receipt replay after process death). Shipping a partial
rehydrate would be `STOP_INVARIANT_WEAKENED`.

The ASPLOS manuscript, if Phase B authorizes one, must state in the first two
pages:

```text
Committed Tensor Process state does not survive worker-process restart.
```

## Stop

- Do not claim sessions survive restart.
- Do not cite CAS receipts as durability across process death.
- Do not start Phase B screening until B2 is frozen (next document).
