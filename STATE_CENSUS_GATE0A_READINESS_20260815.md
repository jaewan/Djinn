# State Census Gate 0A and A40 movement-curve readiness

Date: 2026-08-15 UTC

Audited revision: `5184b7e39d1358c4f947d7908ce799fdfab3f7aa`

Decisions:

- **Gate 0A: not ready to run and not passed.**
- **A40 movement curve: execution not authorized; protocol drafting only.**

## Gate 0A readiness ledger

The State Census unit suite passes 326 tests with one warning. That is useful
component evidence, but the prospective Gate 0A criteria in
`docs/STATE_CENSUS_RESEARCH_PLAN.md` require a frozen contract and integrated,
independently-oracled gate campaign. No such campaign or Gate 0A artifact exists.

| required condition | current evidence | readiness |
|---|---|---|
| approved supported observation contract and frozen F0 scope | the research plan identifies the scope, but its status is `Proposed`, protocol version 0.4, freeze state `Draft`; the F0 action remains unchecked | blocked |
| frozen F1 schemas, reason codes, artifact layout, adapter API, privacy policy, and data firewall | strict schema code exists at `SCHEMA_VERSION = "0.1.0"`, with enums and decoding tests; there is no approved F1 freeze artifact covering the full required surface | blocked |
| independent truth for bytes, aliases, offsets, shapes, strides, and layouts | declarative oracle code is independent of collector identity calculations; one fixed adversarial fixture and 100 seeded one-dimensional alias fixtures check bytes/aliases, while fixed tests cover selected 2-D shape/stride/offset cases | partial |
| at least 100 seeded cases per frozen fixture family | 100 seeds exist only for `random_alias_fixture`; fixture families have not been prospectively enumerated, and mutation, unsupported/native, reuse, repeatability, and divergence families do not each have 100 seeded cases | blocked |
| planted mutation detection at tensor, 64 KiB, and whole-storage granularity | full-storage chunk hashing/comparison exists and one constructed oracle test plants changes in three 64 KiB chunks; there is no integrated 100-case-per-family collector campaign proving all three detection levels | partial |
| allocator address reuse never merges storage lifetimes | tests cover an observation gap and an injected live-wrapper/token collision; there is no actual allocator-reuse stress oracle, and the collector explicitly records entirely-between-boundary reuse as unobservable | blocked |
| detected Unknown/unsupported for opaque, native, hidden, and unsupported cases | rooted unsupported objects/layouts produce structured issues; native/custom allocations and hidden between-boundary activity are disclosed as global coverage limitations, but unrooted hidden/native cases are not detected per occurrence | partial, insufficient for the broad criterion |
| deterministic normalized repeatability | one traversal test compares ordering across two collectors; no complete normalized-record equivalence campaign exists across the frozen fixture families | blocked |
| zero state/output divergence versus matched uninstrumented fixtures | replay-comparison component tests exist, but no matched instrumented/uninstrumented fixture campaign records the gate oracle | blocked |
| operational separate uninstrumented timing path | no operational timing runner or evidence artifact was found in `state_census/`, `tests/state_census/`, or the experiment protocols | blocked |

The plan's hardware declaration also names two A100-PCIE-40GB GPUs, while this
session's measured device is one A40 with 46,068 MiB. F0/F1 must correct and
freeze the actual Gate 0A execution environment before evidence is acquired.

## What the 326 tests establish

Collected test counts are 104 oracle, 104 telemetry, 23 confusion, 20 schema,
19 audit-evidence, 12 replay, 11 decision, 10 collector, 10 workload-manifest,
7 frozen-probe, 4 mutation, and 2 coverage tests. They establish substantial
unit-level building blocks: strict schemas, independent alias fixtures, exact
rooted-storage accounting, structured unsupported records, chunk comparison,
and conservative audit decisions.

They do not supply prospective fixture-family denominators, an integrated gate
runner, matched uninstrumented execution, or a sealed Gate 0A result. Therefore
the only accurate label is **not ready**, not pass or fail.

## Minimum path to a legitimate Gate 0A run

1. Obtain research-lead approval of a concrete F0 artifact: supported v0
   observation contract, fixture-family enumeration, literal field-wise oracles,
   exact Gate 0A decision rule, and corrected hardware scope.
2. Freeze F1: exact record and artifact schemas, enums/reason codes, adapter API,
   privacy/data firewall, normalization rules, and independent ownership
   boundaries.
3. Add an independent gate runner with at least 100 prospectively seeded cases
   for every frozen family, including mutations, actual address reuse,
   unsupported/native/opaque cases, and repeated normalized captures.
4. Add matched instrumented and uninstrumented executions with complete
   state/output oracles and an operational separate timing path.
5. Seal every attempt with exact provenance and a prospective pass/fail ledger.

Do not select or run the 8-10 application pilot until its application list,
natural boundaries, adapters, budgets, and Gate 0B thresholds are frozen without
state outcomes. Do not infer CAS or copy-on-write requirements from census
observations.

## A40 movement-curve decision

The prerequisite record repair is complete, but no movement-curve protocol is
present under `experiments/`. The handoff requires a new committed protocol
before execution, so no curve was run.

A protocol may now be drafted for isolated feasibility calibration, provided it
freezes the required 1, 8, 32, 64, 256, 512, and 1024 MiB cells; one-tensor and
fixed many-tensor layouts; D2H/H2D direction; cold/warm allocation; isolated and
declared contention; fresh-worker blocks; repetitions, timeouts, sampler cadence,
failure treatment, tail support, capacity stops, and complete byte/overlap/
memory/cleanup receipts.

Even a valid curve would establish only device/host transfer feasibility on this
A40. It cannot establish application value, an economically parkable size, or an
H3 improvement without a natural same-workload state/wait/SLO trace. The v3
64 MiB state study further shows that the semantically matched server-local
pinned-host actor was descriptively faster than Djinn park/restore, so the strong
baseline must remain in any later application-valued comparison.
