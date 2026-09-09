# H-SEB v1.1: confirmatory harness correction amendment

Status: **frozen after the v1 development result and before any corrected code or
corrected execution**

Date: 2026-08-19

This amendment imports H-SEB v1 unchanged except for three measurement repairs.
The v1 raw result and its defects remain preserved at
`artifacts/asplos/seb_local_feasibility_20260819_08dfa05/`.

## 1. Corrections

1. Every successfully executed lane is scattered out of the batch allocation.
   Outputs that do not alias authoritative state are cloned into request-private
   storage. Outputs that alias authoritative state are rebuilt from the frozen
   storage/view recipe. E1 must therefore be judged on its scattered output, not a
   lane view into the batch allocation.
2. Every negative case records a digest of an explicit committed-state fixture
   immediately before and after the compatibility decision. `effect_free` is the
   equality of those digests, not a literal constant. The trace execution uses a
   distinct scratch clone and is never itself called the refused request.
3. Add a separately implemented explicit classifier whose inputs are manually
   supplied program, guard, read, write, version, unknown and randomness fields.
   Compare it case-by-case with the derived effect classifier. The baseline match
   field is true only if all E1--E9 decisions agree. A constant or expected-label
   comparison is forbidden.

## 2. Unchanged boundaries

P1--P5, E1--E10, storage-granularity conflicts, native oracle, plant catalogue,
SE/B/D reducer, unsupported-program denominator, and all stop rules remain exactly
as frozen in v1. No performance result, workload claim, remote-system claim or
server implementation is authorized by this amendment.

The corrected implementation and reducer must be committed before a corrected
aggregate is read. If v1.1 again exposes a load-bearing harness defect, it is
preserved and superseded rather than repaired in place.
