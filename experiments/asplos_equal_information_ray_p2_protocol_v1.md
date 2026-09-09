# Equal-information Ray resident-state comparison protocol v1

Status: prospective confirmatory protocol. Frozen before adding registered
program invocation to the Ray arm, building the comparative harness, or reading
any comparative P2 latency.

## Question and scope

Can a competent Ray/PyTorch actor, given the same P2 storage/effect information,
match Djinn's optimized storage-native transaction boundary?

This is a local separate-process mechanism comparison. It is deliberately not
the broader trace/deployment acceptance in
`ray_trace_baseline_acceptance_protocol_v1_1.md`: no physical two-host,
production trace, component-cache, or network-throughput claim is made.

## Arms

- **D:** one StorageGraph worker process on the A40, persistent bounded TCP,
  optimized storage-native publication, CPU metadata authority, registered P2
  ATen graph, resident output descriptors, fenced session and replay receipts.
- **R:** one real Ray actor process on the same A40. The P2 callable is deployed
  once and invoked by exact SHA-256 identity; program serialization is outside
  the endpoint. Base and delta are persistent versioned handles. The actor stages
  the alias-preserving authoritative handle graph, executes the trusted bounded
  synchronous callable, advances storage-group versions, publishes under its
  serial mailbox, and returns metadata with no tensor payload.

Ray is explicitly told which handle is writable. Djinn derives that fact from
the captured ATen effect closure. Both arms receive identical initial bytes,
shape, dtype, alias partition, ownership, expected versions, output policy,
TTL, retry identity, and warm/cold status. Neither arm includes registration,
seed, first use, cleanup, or final materialization in the boundary.

## Acceptance before timing

Both arms must pass: distinct worker PID; real A40 execution; CPU client with no
visible GPU; exact P2 value/topology result; resident state with zero tensor
payload during measured calls; ownership refusal; stale version/generation
refusal; mutate-then-raise atomicity; same-ID/different-content refusal; exact
retry executes once; explicit cleanup; and live version progression. Ray may
not import Djinn. Djinn may not import the Ray baseline.

Any missing positive or non-firing defect plant makes the performance result
`INDETERMINATE_BASELINE`.

## Performance

On the A40, run 512x512 and 1024x1024 float32 P2. For each size use five fresh
process repetitions, seeds 20260850--20260854, three warmups, and 30 randomized
paired measured calls. Both arms remain resident concurrently and pair order is
seeded. Preserve raw client-observed boundary latency, actor/server PID and
device, request/reply application bytes where observable, internal phase data,
state bytes, and correctness results. The process repetition is the statistical
unit.

## Frozen interpretation

Let `R/D` be the ratio of the median of five run-level median boundaries.

- `RAY_MATCHES` if 0.90 <= R/D <= 1.10.
- `DJINN_FASTER` if R/D > 1.10 and at least four of five per-run ratios exceed
  1.0 at both sizes.
- `RAY_FASTER` if R/D < 0.90 and at least four of five ratios are below 1.0 at
  both sizes.
- otherwise `PRACTICALLY_INCONCLUSIVE`.

The direction is interpreted only after correctness. A Djinn win must be
attributed by ablation between selective storage-native staging/digest/CAS and
Ray's explicit safe-codec transaction; it is not evidence that Ray cannot
implement resident state. A Ray match defeats performance exclusivity but leaves
automatic PyTorch effect derivation as a possible integration contribution. A
local result establishes no physical-network or application-level benefit.
