# Storage-native publication failure audit (2026-08-20)

Status: post-result diagnostic and code audit. This record does not amend, replace,
or re-score `asplos_storage_native_publication_results_v1.md`. The v1 verdict
remains `FAIL_INCREMENTAL_PERFORMANCE` because its A40 approximately-1-MiB row
missed the prospectively frozen 40% threshold.

## 1. What the failed row means

The sealed v1 run measured 12.748 ms for canonical resident publication and
8.964 ms for storage-native publication, a 29.685% reduction. The failure is real
under the frozen decision rule. It is not, however, a stable estimate of the
mechanism's steady-state cost.

Under the same A40, environment, 512x512 P2 state, 3 warmups, 30 trials, seed,
locks, and benchmark program, three fresh five-arm diagnostic processes measured:

| run | canonical resident | storage-native | reduction |
|---:|---:|---:|---:|
| 1 | 15.858 ms | 5.399 ms | 65.956% |
| 2 | 14.354 ms | 8.100 ms | 43.565% |
| 3 | 14.330 ms | 4.646 ms | 67.579% |

Alternating four-arm controls, which omit the explicit-materialization arm,
measured 67.136%, 73.587%, and 67.851%. These diagnostics do not replace v1:
they show substantial process-level variability and that one process median is
insufficient for a robust performance claim. Thread scheduling, allocator state,
pinned-buffer state, and device history are plausible sources, but this audit did
not isolate one as the cause. The v1 artifact also retains aggregates rather than
raw samples, so its slow mode cannot be localized retrospectively.

## 2. Phase profile

A separate 50-boundary, single-arm A40 diagnostic instrumented the existing code
without changing its behavior. Median wall times were:

| phase | median |
|---|---:|
| complete worker execute | 2.312 ms |
| writable-storage continuation construction | 1.261 ms |
| captured P2 execution | 0.347 ms |
| writable-storage clone | 0.081 ms |
| physical-version read | 0.079 ms |
| second authority validation | 0.036 ms |
| authority CAS | 0.114 ms |
| complete TCP/frontend boundary | 3.455 ms |

The main implementation cost is not copy-on-write. It is using the complete
serialization abstraction merely to obtain a content digest: this performs a
device-to-host copy, hashes the bytes, constructs storage/view/header records,
and copies the reusable staging buffer into an immutable payload that publication
then discards. Fixed Python/TCP work is the second large term. The two authority
reads are redundant but together explain only about 0.12 ms in this profile; they
do not explain the v1 slow mode.

## 3. Correctness findings from the code audit

Two P0 defects were found after the v1 seal and are therefore corrections to the
implementation, not retroactive evidence for v1.

1. Storage-native Data lived in `StorageGraphM0Worker._graphs`, outside
   `PersistentStateStore`. Lease cleanup released the 32-byte authority but kept
   the actual CPU/CUDA tensors reachable indefinitely. The worker now registers a
   session-cleanup callback that removes owned graphs and clears every live field;
   explicit worker shutdown uses the same cleanup path. A CPU/A40 plant kills the
   session and requires the graph and live Data to disappear.
2. Frontend request IDs were only `compiled-<sequence>`. Receipts are keyed by
   `(session_id, request_id)`, so two frontend instances or a reconnect under one
   logical session both began at `compiled-1` and collided despite naming different
   graphs/content. Request IDs now bind a fresh client-incarnation nonce. A planted
   two-frontend, one-session test executes both graphs and requires distinct receipt
   identities.

After these repairs, the focused storage-native test file passes 28 tests across
CPU and the available A40. The combined storage-native/guard/remote suite passes
73 tests; adding the registered-transition fencing checks yields 79 passes.

## 4. Remaining boundedness and engineering risks

- A `StorageGraphCompiledSession` has no automatic heartbeat. Ordinary requests
  renew the lease indirectly, but an interactive idle longer than the worker's
  300-second timeout intentionally destroys the graph. A lifecycle paper must
  provide and test a heartbeat/close protocol or state the maximum idle contract;
  it cannot call long human idle transparent today.
- Live Data and receipts remain actor-memory state. Process crash recovery and
  durable transactions are not implemented or claimed.
- Receipt replay is implemented at the worker but not completed as a frontend
  protocol. `run_resident()` does not automatically reconnect and resend the exact
  prepared request after acknowledgement loss, nor expose a durable caller request
  key. The existing plant proves low-level replay, not end-to-end retry recovery.
- The research RPC has no authentication/TLS and collapses remote exception types
  into `StorageGraphRPCError`. It is a mechanism boundary, not a deployable
  multi-tenant security or PyTorch exception-fidelity boundary.
- Authority is represented as a 32-byte tensor in a device-oriented tensor store.
  Reads cross to the host and publication clones/synchronizes it on the GPU. A
  CPU metadata/version ledger would be a cleaner authority boundary.
- `describe()` obtains the authority version and then reads the authority bytes
  again; `read()` validates authority and calls `describe()`, which validates it
  again. These are safe but redundant synchronizations.
- Static write-set derivation is actually a deployment-time execution of the
  captured ATen graph on guarded examples, followed by runtime verification. It
  must not be described as purely static schema analysis.
- Canonical and storage-native execution contain substantial duplicated transaction
  logic. Before broadening the supported program class, shared identity, guard,
  effect, output, receipt, and fencing code should be factored into one path with
  publication engines behind a narrow interface.
- The current scope still requires synchronous, non-escaping, registered ATen
  graphs and an external no-Python-effects certification. It is not arbitrary
  PyTorch transparency.

## 5. Required v2, before another confirmatory number

1. Freeze v2 before changing the hot path. Preserve the 40% practical threshold.
2. Retain every raw boundary and phase sample. Use at least five independent
   process repetitions and treat process/run, not individual request, as the
   replication unit.
3. Compare canonical and native in a paired two-arm harness. Measure explicit
   materialization in a separate randomized campaign rather than allowing its
   allocator/copy history to perturb the publication endpoint.
4. Add internal phase receipts for guard/authority, clone, execute, digest,
   output construction, CAS, RPC encode/decode, and queue time.
5. Replace full continuation construction on the commit path with one canonical
   digest-only storage primitive that shares the continuation implementation's
   staging and SHA-256 rules but produces no payload/header. Plant digest equality
   against `build_continuation` for aliased, noncontiguous, zero-byte, CPU, and CUDA
   storages before timing it.
6. Read authority value and version once per operation, and publish control
   authority in a metadata ledger rather than cloning a GPU tensor if the same
   correctness/refinement proof can be retained.
7. Carry forward every v1 correctness plant plus the new lease-reclamation and
   cross-frontend request-identity plants. No performance result is admissible if
   either fails.
8. Add an acknowledgement-loss test through the public frontend: drop the first
   reply after commit, reconnect, resend the identical request, and require one
   execution, one publication, and a replayed receipt.

Only after v2 is stable should Djinn compare this PyTorch-derived write-local
transaction against the strongest explicit Ray resident-handle composition. The
scientific edge is automatic storage/effect closure with correct publication—not
the existence of a cache, actor, or transaction by itself.
