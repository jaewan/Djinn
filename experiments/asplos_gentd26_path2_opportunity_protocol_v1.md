# GenTD26 Path-2 analytical opportunity protocol v1

**Status:** prospectively specified before running the outcome reducer

**Date:** 2026-08-20

## 1. Question and boundary

This screen asks whether the pinned GenTD26 workload dynamics expose a
consequential physical action that cannot be reproduced from ordinary explicit
component identity, size, load cost, load, and recency. It is a cheap stop/go
screen before selecting or downloading open model artifacts.

The source is Alibaba `cluster-trace-v2026-GenAI` commit
`0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71`. The screen is a reconstruction
opportunity audit. It is not a reproduction of Alibaba's deployment, an
operator-attested semantic observation, or evidence that Alibaba used Djinn or
PyTorch-semantic scheduling.

The named specialized threats are the GenTD26 SoCC'25 system (global cache
coordination, dynamic scaling, heterogeneous fast templates, optimized I/O and
hierarchical cost-aware prefetching) and Rock (dynamic heterogeneous queues and
multilevel adapter placement). Their reported improvements are prior work, not a
Djinn baseline result. FlexPipe is pipeline-refactoring context unless the eventual
endpoint is matched. Consequently, beating bare LRU is never sufficient: the only
passing opportunity is an action unavailable to these explicit component,
profile, cache and prefetch controllers under equal information.

## 2. Frozen population and ordering

Read `lora_request_trace.csv`. Admit every row with a parseable `gmt_create`, a
nonempty `checkpoint_model_version_id`, and an integer `num_lora >= 0`. Preserve
source-row order as the tie breaker after stable ascending timestamp order. Report
all exclusions by reason. Do not filter on request status or outcome: those occur
after the arrival and would leak outcomes into a cache controller.

`data_trace_processed.csv` may be inventoried only. It must not be joined to the
timestamped stream: it has LoRA identities but no request timestamp or released
join key. Component-load and pod telemetry may be inventoried but cannot be joined
to request rows because the timestamped request table lacks `container_ip`.

## 3. Neutral mechanical reconstruction

For caching, map each distinct anonymized base-model label bijectively to
`base/<zero-padded lexicographic rank>`. This relabeling preserves every reuse
distance and makes no model-family claim. Each logical base has size 1 and cold
load cost 1. Capacities are 1, 2, 4, 8, 16 and 32 logical bases. These normalized
units are deliberately neutral because the release supplies neither per-ID bytes
nor per-ID load costs. Results are miss fractions, not absolute GPU bytes or time.

Do not map LoRA count to a LoRA identity. A count is a request attribute, not a
component key. No open artifact is selected by this screen. If and only if the
screen passes the semantic-opportunity rule, a later frozen reconstruction must
map every logical component to a content- and revision-pinned open artifact before
performance comparison. Deferring that choice keeps artifact selection from
manufacturing a positive screen.

## 4. Controllers and metrics

For each frozen capacity, replay the same request order from an empty cache:

- LRU uses only explicit base identity and recency;
- Belady evicts the base whose next use is farthest away, using explicit base
  identity and the future trace. It is an unattainable offline upper bound, not a
  deployable Djinn policy.

A miss is one normalized cold load. Report requests, distinct bases, duration,
miss count/fraction for both controllers, and the absolute percentage-point and
relative miss reduction of Belady versus LRU. The cache-dynamics threshold is met
at a capacity when the oracle reduces misses by at least 5 percentage points and
10% relative. It establishes only that cache policy matters.

## 5. Semantic opportunity rule

Inventory, mechanically, whether each admitted timestamped request exposes:

1. component identity;
2. per-component size;
3. per-component load cost;
4. storage/view topology;
5. effect or storage version;
6. execution guard identity; and
7. a request-to-component-action join.

Return `SEMANTIC_ACTION_CANDIDATE` only if (a) cache dynamics clear the threshold,
(b) at least one of fields 4--6 is observed on the same timestamped decision unit,
and (c) holding all explicit fields 1--3 plus load and history equal, that field
partitions otherwise identical units into different required physical actions in
at least 5% of admitted requests. The physical actions are load, retain, evict,
prefetch, or refuse. A changed estimate with the same action does not count.

Return `EXPLICIT_CACHE_ONLY` when dynamics clear the cache threshold but the trace
contains no eligible non-explicit partition; return `NO_CONSEQUENTIAL_CACHE_DYNAMICS`
when no capacity clears it. Return `INDETERMINATE_TRACE` instead if more than 1% of
source rows are excluded, ordering fails, the source revision differs, or a claimed
non-explicit partition cannot be joined to its decision unit.

The 5-point/10% cache threshold and 5% action threshold are screening thresholds,
not paper endpoints. No confidence interval or causal performance claim is made.

## 6. Plants and stop rule

The reducer must pass these synthetic plants before the natural result is read:

- positive: repeated explicit keys plus an observed version bit that changes the
  required retain/load action for at least 5% of requests returns
  `SEMANTIC_ACTION_CANDIDATE`;
- negative: a cacheable sequence with a useful Belady/LRU gap but no non-explicit
  field returns `EXPLICIT_CACHE_ONLY`;
- no-dynamics: a one-component sequence returns
  `NO_CONSEQUENTIAL_CACHE_DYNAMICS`;
- indeterminate: more than 1% malformed rows or an unjoinable claimed partition
  returns `INDETERMINATE_TRACE`.

After plants pass, run once on the pinned source and write the machine result. If
the result is `EXPLICIT_CACHE_ONLY`, stop Path-2 semantic-policy work: the trace can
still provide workload realism for an evaluation, but it cannot select or validate
a Djinn-only physical action.
