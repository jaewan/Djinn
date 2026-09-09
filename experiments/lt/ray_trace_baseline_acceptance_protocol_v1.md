# Ray/PyTorch trace-baseline acceptance protocol v1

Status: **SUPERSEDED by v1.1.** This file began as the pre-implementation freeze,
but was amended during red-team repair.  It produced no comparative count or
performance result and is not itself the final auditable freeze.

This protocol specializes the strongest-substitute requirements in
`experiments/asplos_public_trace_controlled_deployment_plan_v1.md` section 6.
It does not revise the H-LT1 or G4 protocols and it does not turn their earlier
development measurements into confirmatory evidence.

## 1. Baseline and equal-information rule

The primary substitute is one real Ray actor owning one PyTorch device.  A
CPU-only client submits a serialized callable plus ordinary CPU inputs.  The
actor provides persistent remote tensor handles and a capacity-bounded,
GPU-resident LRU component cache shared across sessions.

The substitute receives every non-semantic fact available to Djinn's controller:

- component id, immutable revision/content digest, declared resident bytes and
  complete explicit profile metadata;
- request/session/generation identity, ownership, deadlines and TTLs;
- the same trace arrival, popularity, batching, capacity, controller action and
  warm/cold boundary; and
- the same model artifacts, dtype, numerical flags, physical GPU and network.

Semantic evidence derived inside Djinn is the only permitted information
ablation.  If a Djinn action can be reproduced from the explicit fields above,
that is baseline success, not information leakage.  The baseline may not import
`djinn` in either the driver or actor process.

## 2. Frozen acceptance matrix

Every load-bearing row needs (a) a positive check on the correct implementation
and (b) a one-defect plant that makes that check fail.  A missing or non-firing
plant is `UNVERIFIED`.  A row requiring unavailable Ray/GPU/physical-host
infrastructure is `NOT_RUN`, never inferred from a CPU unit test.  Either status
makes the baseline gate `INDETERMINATE` and forbids comparative claims.

| row | load-bearing guarantee | required check and defect plant |
|---|---|---|
| B1 | no Djinn dependency | recursively parse/import-monitor baseline closure; plant a `djinn` import |
| B2 | complete immutable component identity/profile | same id with changed revision, digest, size or profile is distinct/refused as appropriate; plant identity that ignores profile |
| B3 | bounded shared GPU LRU | hit avoids load; least-recent unpinned entry is evicted before capacity is exceeded; plant unbounded insertion |
| B4 | in-use component/handle safety | an executing component cannot be evicted and a retained result cannot escape as a mutable alias into component/input storage; plant pin omission and keep-by-detach alias |
| B5 | ownership and monotonic generation fencing | cross-session handle access and stale request/close fail; plant owner/generation bypass |
| B6 | complete request identity | exactly the bound program bytes execute; digest covers ordered handles plus expected versions, exact input bytes/metadata, component identity, keep and TTL; mappings require string keys; plant dual callable authority, unversioned handle, sum-only tensor digest and string-key coercion |
| B7 | idempotent replay | identical retry returns the receipt and advances execution once; plant receipt lookup omission |
| B8 | leases, expiry and explicit cleanup | expired sessions/handles/receipts are swept without access; close/release are observable and idempotent where declared; plant disabled sweep |
| B9 | programmable execution and error fidelity | arbitrary admitted callable runs in one request and its exception class/message are returned; plant exception replacement |
| B10 | observable physical state | endpoint reports component loads/hits/evictions and reasons, cache bytes, handles/sessions/receipts, CUDA allocated/reserved/device-total and peaks; plant counter omission |
| B11 | traffic accounting boundary | per-request logical application bytes are reconciled request/reply and explicitly distinguished from measured transport-wire bytes; plant a missing direction |
| B12 | CPU-only client and real Ray/GPU process | fresh client imports no CUDA torch, actor has assigned GPU, inputs cross a process boundary; plant local/in-process execution |
| B13 | trace replay readiness | every trace event records arrival/request/component/profile/controller identity and produces one request-bound receipt plus before/after resource snapshots; plant missing event identity |
| B14 | configuration attach equality | dtype, numerical flags, cache capacity, runtime and component identities are exposed and mismatch is refused; plant accepted mismatch |

Rows B1--B11 and B14 have CPU-verifiable core checks.  B12 and the device parts
of B3/B4/B10 require the real Ray/GPU deployment.  B13 requires the frozen trace
mapper/replayer.  Passing only the CPU subset is not baseline acceptance.

## 2.1 Specialized incumbent set; Ray alone is not “strongest diffusion”

The implementable primary remains the equal-information Ray/PyTorch service
because it isolates Djinn's mechanism under matched guarantees.  It is not the
only systems baseline and may not be described as the strongest existing
diffusion-serving policy.

The SoCC '25 production-diffusion system is represented by a separately reported
policy abstraction with global cache coordination, dynamic scaling, heterogeneous
fast-instance templates and optimized I/O, plus hierarchical cost-aware prefetch
and eviction.  The abstraction must receive the same reconstructed trace facts;
features absent from GenTD26 remain Unknown rather than imputed to favor it.  See
the [paper record](https://doi.org/10.1145/3772052.3772206) and its
[published technique slides](https://yanyinglin.github.io/assets/pdf/SoCC25_Slides.pdf).

Rock (CLUSTER '25) is represented for LoRA-bearing cases by heterogeneous queues
over task size, adapter load, iteration/service cost and latency sensitivity;
cache-affinity/utilization/cost-aware resource scoring; and multilevel adapter
placement.  See the [authors' paper](https://yanyinglin.github.io/assets/pdf/Cluster25.pdf).

These are **faithful policy abstractions, not reproductions**: the repository does
not possess either production implementation, its full telemetry, or a 64/300+
GPU deployment.  Therefore report three distinct things: (1) matched mechanism
comparison against the programmable Ray actor, (2) replay or offline-policy
comparison against the two specialized abstractions where their required fields
exist, and (3) a feature/scale gap table.  Never fold unavailable production
features into a weak “Ray” label or claim to outperform either paper from a
single-A40 experiment.

## 3. Frozen interfaces and accounting semantics

Component identity is SHA-256 over a canonical record containing
`component_id`, `revision`, `content_sha256`, `declared_size_bytes` and the full
JSON profile.  Cache capacity is charged by the declared resident bytes frozen
by the workload mapping; observed HBM remains a separately reported physical
endpoint.  Entries larger than capacity are refused.  LRU may evict only entries
whose pin count is zero.

Request identity includes exact tensor bytes, dtype, shape, stride and storage
offset.  A checksum of tensor sums is forbidden.  The callable is deserialized
from the exact bytes in that digest; a separate callable argument is forbidden.
Every handle carries an authoritative version, every read binds its expected
version, and all aliased handles whose content/layout changes advance.  Retained
results are safe-codec copied as one graph, preserving internal result aliases
while breaking mutable aliases to inputs and cached components.  Receipt keys
include session, generation and request id; reuse with different content is
refused.  Receipt and handle TTLs are part of request identity.

Traffic has two non-interchangeable fields: `logical_application_bytes`, which
the service can account from serialized program/input/result payloads, and
`transport_wire_bytes`, which must come from the physical transport boundary.
Ray object sizes are not called wire bytes.  Missing wire instrumentation is
reported as unknown, not zero.

## 4. Plant order and decision rule

Order is fixed:

1. run every CPU core positive check;
2. run every CPU defect plant and require the named check to fail;
3. freeze implementation hashes and the remaining Ray/GPU/trace harness;
4. run Ray/GPU/physical-host positives and plants;
5. only after all load-bearing rows pass, run comparative counts or performance.

Any comparative result read before steps 1--4 complete is development data.  The
gate outcomes are `ACCEPTED` (all rows and plants pass), `REJECTED` (a positive
check fails on the intended implementation), or `INDETERMINATE` (`UNVERIFIED` or
`NOT_RUN`).  No performance result can rescue an unequal-information or
guarantee-incomplete substitute.

## 5. Scope and non-claims

Actor-memory generations, receipts, handles and cache do not survive actor loss;
durable restart fencing is not claimed.  Ray remains a process/cluster substrate,
not a straw baseline.  This protocol does not claim multi-GPU placement, absolute
Alibaba sizes, transport-wire accounting from Ray serialization, or successful
physical deployment before rows B12--B13 pass.
