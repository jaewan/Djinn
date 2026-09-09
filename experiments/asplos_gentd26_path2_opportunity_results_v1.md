# GenTD26 Path-2 analytical opportunity result v1

**Status:** deterministic development/descriptive result: `EXPLICIT_CACHE_ONLY`;
stop semantic-policy construction from this trace, but do not call this a
confirmatory prospective result

**Date:** 2026-08-20

Protocol:
`experiments/asplos_gentd26_path2_opportunity_protocol_v1.md`

Machine snapshot (provenance hashes, but no prospective commit boundary or sealed
manifest):
`artifacts/asplos/gentd26_path2_opportunity_20260820`

## Provenance correction

Protocol, implementation and result were created in one shared dirty worktree and
were not separated by an immutable repository commit. The provenance field formerly
named `implementation_commit` was therefore misleading: HEAD did not contain the
untracked implementation. It is corrected to `repository_head_at_run`, with
`implementation_tracked_at_run=false`. The per-file SHA-256 values do bind the
bytes used, but they do not manufacture a prospective freeze. This record is
descriptive/development evidence.

## Exact result

The reducer inspected the pinned GenTD26 commit
`0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71`. Of 26,823 timestamped request rows,
26,798 were admitted and 25 (0.0932%) were excluded for missing base-model
identity, below the prospectively frozen 1% indeterminacy threshold. The admitted
stream spans 1,989,367 seconds and contains 86 base-model labels.

Under the neutral one-unit-per-base reconstruction, the explicit-ID cache results
were:

| Capacity | LRU misses | LRU miss % | Belady misses | Belady miss % | Absolute reduction |
|---:|---:|---:|---:|---:|---:|
| 1 | 20,002 | 74.64% | 20,002 | 74.64% | 0.00 points |
| 2 | 15,393 | 57.44% | 11,904 | 44.42% | 13.02 points |
| 4 | 9,074 | 33.86% | 5,845 | 21.81% | 12.05 points |
| 8 | 3,935 | 14.68% | 2,249 | 8.39% | 6.29 points |
| 16 | 1,393 | 5.20% | 777 | 2.90% | 2.30 points |
| 32 | 544 | 2.03% | 282 | 1.05% | 0.98 points |

Capacities 2, 4 and 8 clear both the frozen 5-percentage-point and 10%-relative
cache-dynamics thresholds. Thus component locality and churn can make physical
residency policy consequential. Belady uses future explicit component IDs, so this
is an upper bound on better explicit caching, not a Djinn result.

The semantic-opportunity fraction is exactly zero in the released timestamped
decision units. Those units expose base-model identity and LoRA count, but not
per-component size or load cost, LoRA identity, storage/view topology,
effect/storage version, execution guard identity, or a request-to-component-action
join. The separate processed table exposes LoRA identities but has no timestamp or
released join key; joining it would invent order. The pod/load tables cannot be
joined request-by-request because the request table lacks `container_ip`.

All six reducer tests pass, including positive, explicit-only, no-dynamics,
malformed and unjoinable plants. The verdict is therefore
`EXPLICIT_CACHE_ONLY`, not `INDETERMINATE_TRACE`.

## Scientific interpretation

GenTD26 is useful production-derived workload realism and demonstrates a real
cache-policy opportunity. It does not expose a fact from which Djinn can select a
different load, retain, evict, prefetch or refuse action beyond an equal-information
explicit component controller. The stronger relevant threats already include the
SoCC'25 GenTD26 system's global cache coordination, dynamic scaling, heterogeneous
fast templates, optimized I/O and hierarchical cost-aware prefetching, and Rock's
dynamic heterogeneous queues and multilevel adapter placement. An LRU win would
not distinguish Djinn from those systems.

Per the frozen stop rule, do not select open artifacts or build a semantic policy
to rescue this screen. Path 2 may remain a workload generator for controlled
evaluation, but it cannot independently support “PyTorch semantics improve
scheduling,” “Alibaba validates Djinn,” or an Alibaba deployment claim. A positive
semantic-resource claim requires investigator-controlled applications that
naturally exercise a storage/effect/guard distinction, with the same controller
and an equal-information explicit ablation.
