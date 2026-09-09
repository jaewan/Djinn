# Guarded-capsule binary transport protocol v1.2

Date frozen: 2026-08-21. Status: **PROSPECTIVE CORRECTIVE AMENDMENT**.

V1.1 completed all raw transfers but the finalizer rejected it before producing
any performance verdict because it required endpoint RSS to exhibit exactly
zero growth after warm-up. Both arms may legitimately retain a bounded amount
of allocator/interpreter memory on later transfers. The raw v1.1 campaign is
preserved and permanently excluded from v1.2 results and threshold selection.

This amendment changes only the host-RSS stability predicate. All wire, CPU,
correctness, process, order, replication and cleanup rules remain unchanged.

## Bounded RSS rule

For each endpoint in each process run, let `R0` be resident bytes immediately
after all excluded warm-ups and immediately before the measured block, and let
`R1` be resident bytes after the measured block. The endpoint passes when

`R1 - R0 <= max(16 MiB, 0.05 * R0)`.

The absolute 16 MiB term covers bounded Python/allocator arena growth for small
payloads; the 5% term prevents a large process from converting an unbounded
leak into an apparently harmless fixed allowance. Negative growth is retained.
Peak RSS remains reported descriptively and may exceed `R1` while processing a
bounded payload. Connection count must remain one, active connections and
in-flight raw bytes must return to zero, the listener must close, and thread
counts must satisfy their existing gates.

This rule is fixed before any v1.2 transfer. It is not evidence that v1.1
passed: v1.1 remains invalid under its own validator.
