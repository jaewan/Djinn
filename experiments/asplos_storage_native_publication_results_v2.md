# Storage-native publication v2 results

Protocol commit: `4f5d466`  
Implementation commit: `8cf1525`  
Complete harness commit: `dbcdbf7`  
Frozen reducer commit: `ab5a58c`  
Artifact: `artifacts/asplos/storage_native_publication_v2_20260820_dbcdbf7`

## Verdict

`PASS_V2_PERFORMANCE`, with `PASS` correctness and non-vacuity.

This does not revise v1. V1 remains `FAIL_INCREMENTAL_PERFORMANCE` under its own
single-run five-arm protocol. V2 answers a different, prospectively frozen
question using raw samples and five process repetitions.

## Correctness and identity

The locked CPU/A40 gate passed 167 tests. Digest-only SHA-256 equals canonical
continuation storage checksums across contiguous, aliased, noncontiguous, offset,
equal-valued-distinct, zero-byte, multiple-dtype, CPU, and CUDA cases. Plants cover
one-byte changes and bytes outside a named view.

The storage-native engine retains the complete v1 plant set and additionally
passes session reclamation, cross-frontend receipt identity, public frontend
acknowledgement-loss replay, digest-failure atomicity, and phase-telemetry plants.
Every measured resident P2 boundary carried zero output manifest and payload
bytes, and staged/hashed bytes equalled the writable base storage exactly.

## Performance

Values below are medians of five independent run-level medians. Each run used a
fresh process; raw boundaries and randomized pair order are retained.

| device | state | canonical | storage-native | median reduction | runs >=40% | explicit materialize |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 112 B | 4.124 ms | 3.054 ms | 26.0% | 0/5 | 2.202 ms |
| CPU | 1.05 MiB | 13.521 ms | 6.775 ms | 48.7% | 5/5 | 30.894 ms |
| CPU | 4.20 MiB | 31.111 ms | 8.309 ms | 73.3% | 5/5 | 106.082 ms |
| A40 | 112 B | 4.904 ms | 3.528 ms | 27.6% | 0/5 | 2.375 ms |
| A40 | 1.05 MiB | 12.882 ms | 5.826 ms | **57.2%** | **5/5** | 32.932 ms |
| A40 | 4.20 MiB | 32.280 ms | 7.190 ms | **78.0%** | **5/5** | 101.603 ms |

The five A40 reduction values were 53.7--64.4% at approximately 1 MiB and
74.8--80.1% at approximately 4 MiB. The 112-byte p95 guard passed: the median
run-level p95 was 4.732 ms native versus 7.359 ms canonical.

Median-of-run-median native phase costs on A40 were:

| phase | 1 MiB | 4 MiB |
|---|---:|---:|
| authority validation | 0.154 ms | 0.119 ms |
| writable-storage clone | 0.155 ms | 0.101 ms |
| captured execution + synchronization | 0.731 ms | 0.442 ms |
| storage digest | 2.180 ms | 4.333 ms |
| output construction | 0.118 ms | 0.070 ms |
| authority staging/publication | 0.137 ms | 0.090 ms |

Hashing remains the dominant scaling term. Explicit materialization remains much
more expensive than resident publication, reinforcing that Data must stay resident
across multiple operations for this mechanism to be useful.

## Causal caution

V2's pass must not be described as a 2x implementation speedup over v1. The v1
audit already showed that its one A40 1-MiB run was unstable. A post-result
descriptive microbenchmark under the same lock measured digest-only construction
only 9.5% faster than full continuation construction at 1 MiB and 8.7% at 4 MiB.
The single authority snapshot saves a fixed small term. Most of the difference
between the sealed v1 row and v2 is attributable to the more robust replicated,
two-arm measurement rather than these code changes. A transaction-level old/new
ablation is still required before assigning a causal speedup to either change.

## Deviations and excluded data

An initial 30-file batch at harness commit `23b10bb` was never reduced or used.
Before inspecting outcomes, audit found that it retained neither the zero-payload
receipt fields nor an independent native reference. It is preserved under
`artifacts/asplos/storage_native_publication_v2_incomplete_20260820_23b10bb` as
incomplete development data. The complete 60-file campaign was rerun only after
both checks were committed at `dbcdbf7`.

## Scientific interpretation

V2 establishes a robust local mechanism result for frozen P2: PyTorch storage and
effect information can drive correct write-local transactional publication, and
the resulting resident boundary is substantially cheaper than Djinn's canonical
full-graph publication at meaningful state sizes.

It does not establish an application benefit, physical-network benefit, arbitrary
PyTorch transparency, crash durability, or superiority to a competent explicit
Ray actor. The next paper-facing gates are a frozen old/new causal ablation, the
strongest resident-handle Ray baseline under equal information, and at least one
real application where automatic storage/effect closure changes an end-to-end
operator outcome.

## Repository validation

- focused digest/storage-native/guard/remote/continuation/fencing: 167 passed;
- broad non-GPU: 1,632 passed, 1 skipped, 30 deselected, 4 strict xfailed;
- GPU under the host-performance and gpu0 locks: 29 passed, 1 skipped; and
- claim/citation gates: 130 passed, with 0 problems across 20 documents and 26
  claims.
