# Storage-native incremental publication result v1

Status: **CORRECTNESS PASS; WRITE-LOCALITY PASS; FROZEN PERFORMANCE GATE FAIL**

Date: 2026-08-20

Protocol: `experiments/asplos_storage_native_publication_protocol_v1.md`, frozen
at `c30db2e` with SHA-256 `05326e5c…`. Implementation: `c386044`; plants:
`9421f21`; complete benchmark harness: `4bb5655`. Evidence:
`artifacts/asplos/storage_native_publication_20260820_4bb5655`.

## Verdicts

- `PASS_NATIVE_CORRECTNESS`: 69/69 post-commit focused tests pass on CPU/A40.
- `PASS_WRITE_LOCALITY`: P1 stages/hashes zero authoritative bytes; P2 stages
  and hashes only base storage; P3 stages/hashes exactly `w1` and `w2`.
- `FAIL_INCREMENTAL_PERFORMANCE`: the A40 approximately-1-MiB median reduction
  is 29.7%, below the frozen 40% threshold. Other size/device rows cannot rescue
  this conjunction.
- `EXPLICIT_REPRODUCIBLE`: a trusted Ray/PyTorch actor given the same captured
  graph, write closure, storage topology and versions can reproduce the mechanism.

The bounded frontend therefore does not switch its default from canonical
publication under v1's rule.

## What was implemented

The storage-native arm retains a live graph with one durable logical ID per unique
PyTorch storage. Deployment derives the writable input-alias closure from exact
captured ATen schemas. Each transaction:

1. checks session, epoch, worker, program, guard, graph, continuation, authority,
   logical versions and request identity;
2. clones only writable unique storages and rebuilds every view over those clones;
3. dispatches the captured graph while refusing any schema write to an unstaged
   authoritative storage before the operator executes;
4. verifies actual runtime writes and rejects storage rebinding;
5. hashes only writable storage and constructs a content-bound commit hash over
   prior commit, request, complete storage digests, view table and versions;
6. conditionally publishes a 32-byte authority value and request receipt; and
7. installs the matching live graph before releasing the graph lock.

Explicit materialization serializes and verifies the live graph on demand. It is
not on the resident fast path.

## Correctness and adversarial evidence

Plants cover mutation through aliases, P3 multi-storage atomicity, omitted static
alias writes, unexpected writes, mutation followed by a value-dependent exception,
output-construction failure, stale versions, conflicting replay, output-mode
identity, metadata-only writes, topology rebinding, authority-only publication,
live-graph-only identity change, storage-digest corruption and a reader racing a
writer paused immediately before authority publication. The reader cannot observe
staged storage; failed transitions leave values, versions, authority and receipts
unchanged.

The guarantee remains actor-process publication/replay. The live graph is not
recovered after process loss, and external effects are excluded.

## Complete-protocol diagnostic performance

All runs use persistent loopback TCP, randomized arm order and exact native P2
semantics. Times are medians.

| device | unique state | canonical resident | storage-native | reduction | explicit materialize |
|---|---:|---:|---:|---:|---:|
| CPU | 112 B | 5.20 ms | 4.03 ms | 22.4% | 3.04 ms |
| A40 | 112 B | 6.54 ms | 4.28 ms | 34.5% | 3.41 ms |
| CPU | 1.05 MiB | 16.51 ms | 7.68 ms | 53.5% | 33.03 ms |
| A40 | 1.05 MiB | 12.75 ms | 8.96 ms | **29.7%** | 32.90 ms |
| CPU | 4.20 MiB | 34.77 ms | 14.02 ms | 59.7% | 108.85 ms |
| A40 | 4.20 MiB | 29.37 ms | 12.76 ms | 56.5% | 96.97 ms |

The 112-byte p95 condition passes: native is 4.90 versus 7.89 ms on CPU and 5.70
versus 9.18 ms on A40. P2 stages/hashes 80 of 112 bytes, 1,048,576 of 1,052,672
bytes, and 4,194,304 of 4,202,496 bytes respectively.

Earlier development runs without the explicit-materialization arm showed larger
A40 reductions (70.0% at approximately 1 MiB and 70.4% at approximately 4 MiB).
They are excluded from the verdict because they did not complete §7's requirement
to measure explicit materialization separately. The complete-protocol run is the
load-bearing result; selecting the earlier number would be outcome-dependent.

## Interpretation

The mechanism is correct, genuinely incremental and often substantially faster.
It is not yet robustly above the frozen practical threshold. Its remaining cost is
dominated by request/receipt authority, GPU-to-host content hashing of the written
storage and fixed Python/RPC dispatch. Materialization remains deliberately
expensive because it serializes the entire graph; applications must keep Data
resident across multiple operations for this design to make sense.

This is stronger implementation evidence for Djinn's PyTorch edge: exact storage
and effect information enables automatic write-local transactional publication.
It is not unique functionality and not yet an ASPLOS result. Before another timing
study, profile the A40 native path under the complete five-arm setup and freeze a
new optimization target. Do not rerun v1 in pursuit of a passing outcome or
discard the complete run in favour of earlier development data.

## Next gate

1. Preserve v1 as a failed performance gate.
2. Profile authority validation, storage cloning, D2H hashing, receipt publication
   and RPC independently under the complete setup.
3. Freeze a v2 optimization only if one measured component explains the unstable
   1-MiB row; likely candidates are asynchronous device hashing/staging or removing
   redundant authority synchronization without weakening content identity.
4. Independently implement the process-safe deployment catalog.
5. Compare against the resident-handle Ray baseline and a real application only
   after a robust local mechanism result exists.
