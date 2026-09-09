# Guard-qualified StorageGraph integration result v1

Status: **BOUNDED INTEGRATION PASS; POLICY UNIQUENESS DEFEATED; PERFORMANCE DEVELOPMENTAL**

Date: 2026-08-20

Frozen protocol: `experiments/asplos_guard_qualified_storagegraph_protocol_v1.md`
at commit `fbd599c`. Implementation commits: `a65d4bf`, `8bea67d`,
`f851387`, `a8a9ce4`, and `11c2bb1`. Evidence:
`artifacts/asplos/guard_qualified_storagegraph_20260820_11c2bb1`.

## Result

`PASS_INTEGRATION` holds for the frozen P1--P3 scope. An unchanged callable is
captured at deployment into an exact guarded ATen graph. P1 is exact; P2
preserves mutation through transposed/narrowed views and the client-visible
alias partition, stride and offset; P3 preserves loss and in-place weight
updates. Ownership, continuation, program, guard, request, worker generation,
epoch, physical version and logical storage version are checked. Publication and
request-bound replay are atomic within the Djinn actor/state protocol. The final
post-commit CPU/A40 loopback run passes 45/45 focused tests. One test launches a
fresh CUDA worker in a distinct process and drives P2 over TCP from the parent.

Admission returns `PROFILE_DIFFERENTIAL`: three 4 KiB aliases are 12 KiB under
per-view accounting but 4 KiB physically. With a 1 KiB Stack bound and 8 KiB
capacity, the per-view profile refuses while storage-aware admission accepts.
It also returns `EXPLICIT_MATCHES`: an equal-information explicit controller
given the same alias topology and guard identity makes exactly the same decision.
Therefore `UNIQUE_ACTION` is false. Storage-aware accounting matters, but this
policy is not uniquely Djinn's.

## Resident execution optimization

The first implementation synchronized all committed Data after every boundary.
The optimized path leaves authoritative Data on the worker, returns Stack tensor
payloads, and represents Data-aliasing outputs as typed resident views. Explicit
`materialize()` synchronizes into the original client mirrors. Resident requests
bind output mode into request identity; normal materialized execution refuses a
stale local mirror. P2 can execute repeatedly without state egress and later
materialize the exact native result. P3 returns only its scalar loss and retains
the updated weights.

This arm was added after the v1 protocol froze its reconnect-versus-persistent
transport comparison. It is reported as a prospective implementation repair and
diagnostic ablation, not as a confirmatory comparative paper endpoint.

## Diagnostic performance

All figures are medians over randomized post-warmup trials on single-host
loopback. Framed byte counts are exact canonical application bytes, not TCP/IP or
physical-network traffic.

| device/state | reconnect | persistent/materialized | persistent/resident | resident reply |
|---|---:|---:|---:|---:|
| CPU, 112 B | 15.73 ms | 9.90 ms | 4.77 ms | 2.91 KiB |
| A40, 112 B | 17.80 ms | 9.38 ms | 5.24 ms | 2.91 KiB |
| A40, 1.05 MiB | 88.02 ms | 79.96 ms | 13.24 ms | 2.94 KiB |

At 1.05 MiB, materialized replies are 2,810,834 framed bytes while resident
replies are 2,941 bytes; resident execution lowers median boundary time by
83.4%. Persistent connections matter mainly for small state (47.3% on the 112 B
A40 fixture) and only 9.2% at 1.05 MiB, where serialization dominates.

These numbers establish two local bottlenecks and the effects of removing them.
They do **not** establish global performance optimality, a Ray advantage, physical
disaggregation speed, SLO-goodput, or application value.

## Efficiency and remaining architecture gap

The resident wire path is efficient in the important sense that committed Data
does not egress and aliasing views are not copied independently. It is not yet a
production-optimal storage runtime. The actor still reconstructs a continuation,
builds before/after canonical storage snapshots, hashes state, and republishes a
contiguous encoded continuation on every transaction. The 1.05 MiB resident
boundary still costs 13.24 ms, and the earlier 4.20 MiB development sweep cost
32.99 ms. The next optimization must be storage-native incremental publication:
retain a live unique-storage graph, stage only schema-declared writable storages,
reuse unchanged storage digests/chunks, validate runtime effects, and atomically
swap committed storage versions. That change needs a separately frozen protocol
and failure/alias plants; bypassing canonical publication merely to improve a
benchmark would weaken the guarantees.

## Scope and forbidden interpretations

- The frontend currently binds named state explicitly; it is not arbitrary-
  Python or zero-annotation transparency.
- Low-level P2 execution passes across a separately spawned CUDA process and TCP.
  Deployment capture in the high-level frontend still has direct access to the
  worker object; a process-safe deployment catalog is not implemented there.
- All transport evidence is single-host loopback, not a physical network result.
- `make_fx` tracing and the explicit no-external-effects certificate are
  deployment premises. External-effect exactly-once and crash durability are not
  claimed.
- The equal-information controller matches the storage-aware action. The novelty,
  if later established, must come from automatic PyTorch derivation plus
  transactional integration and a causal real deployment outcome—not from the
  capacity arithmetic itself.

## Next gate

Before an ASPLOS performance claim: (1) freeze and implement storage-native
incremental publication; (2) run the same frontend across a separately launched
worker process and then a physical host pair; (3) compare against the resident-
handle Ray baseline under identical trust and guarantees; and (4) demonstrate a
real application where automatic storage/effect/guard derivation changes a
consequential action or materially reduces correct integration effort. Until
then the positive paper remains deferred.
