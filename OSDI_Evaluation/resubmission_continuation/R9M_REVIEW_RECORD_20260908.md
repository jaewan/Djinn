# R9-M two-stage agent review record

The owner explicitly requested implementation agents followed by a different
review set. These are AI-agent reviews with bounded roles, not a human expert
panel, independent experiments by outside authors, or a novelty verdict.

## First stage

| Agent task | Owned work | Execution |
|---|---|---|
| `r9m_fused_implementation` | Fused native prototype and independent tiny-model tests | Main agent ran tests and later guarded GPU qualification |
| `r9m_attribution_measurement` | Strict R9-L raw reduction, tests, timing-scope report | Seven tests + 92 subtests; all twenty existing acquisitions reduced |
| `r9m_runtime_attribution` | Runtime flow review, two-provider CPU census and source custody | Four tests in each environment, four census cells; failed missing-pytest launch preserved |

Main agent owned the plan, prospective GPU protocol, acquisition, independent
saved-output reducer, guard tests, integration, result record and closure.
No first-stage agent edited production code. Tests and model acquisitions used
serialized host/GPU windows; no new GPU timing comparison was conducted.

## Fresh second stage and dispositions

### Correctness — `r9m_fresh_correctness_review`

Read the fused helper, independent oracle, selected provider's reshape/masking,
qualification and audit. Found two bounded issues: pruned attention geometry
could be accepted with empty head slices, and CPU prerequisite identity was not
revalidated in reduction. Main agent added refusal/tests and dependency checks;
the reviewer re-read and accepted both repairs.

After acquisition the reviewer verified six evidence manifests and independently
loaded every saved case without importing `fused_audit`. Maximum errors matched
exactly: clean 0.00006866455078125, corrupt 0.00008392333984375, intervention
margin 0.00009918212890625, and effect 0.000152587890625 nat. All 24 attention-row
sequences total 960. Final disposition: bounded feasibility PASS; no blocker.

### Measurement — `r9m_fresh_measurement_review`

Independently recomputed all twenty original R9-L endpoints/phase medians and
four provider census cells. Identified missing binding between the fused capture
and its exclusive GPU guard. Main agent added exact command/output/frozen binding,
foreign-free/clean/monotonic census checks, copied evidence, eleven invalid guard
controls, and closure re-reduction. Reviewer confirmed the repair.

After execution the reviewer independently recomputed all 24 tensor cases,
verified frozen/executed/audit manifests and qualified source bytes, and checked
five guard samples and the sole observed GPU PID. Resource peaks satisfy the
declared bounds. Final disposition: no blocking measurement issue for static-map
expressibility. The twelve guard tests are one valid and eleven invalid cases,
not twelve negative mutations.

Low-priority automation limit remains in `runtime_attribution_seal.py`: it checks
provider/cell/result identities but does not itself enforce identical helper/test
source hashes and exact commands across all inputs. The fresh reviewer manually
checked those equalities for all seven actual captures. This is a future script
discrimination gap, not a claim that the current census inputs were unmatched.

### Scientific direction — `r9m_fresh_scientific_review`

Read the submitted OSDI manuscript, governing plan, J/K/L results and M code/
attribution records. Distinguished useful architecture from necessity of a
particular computation. Its final assessment used the main agent's audited GPU
figures; it did not independently execute or recompute GPU tensors.

Verdict: **NARROW**. The current static map is not a persistence-differentiation
candidate. Correct public continuations and separately qualified oversized work
remain supported; comparative application benefit and relative affordable reuse
remain unestablished. A later external decision alone does not distinguish Djinn
from an equally informed state-retaining NN worker. Larger-than-HBM execution
alone also does not distinguish them when both skip the same prefix/traffic.

The sequence of competent local packets risks becoming an engineering treadmill.
The next decision must specify one surviving difference in useful work, necessary
state/placement or integration responsibility, and its falsifier. Do not silently
replace this checkpoint with fused-service integration, a pressure sweep, broad
application search or another tuning campaign. This does not establish that the
original authors lied or that every historical cloud result was invalid.

## Main-agent synthesis

All blocking issues identified for this packet were addressed before the single
GPU acquisition. Its independent result is a static-development-map counterexample,
not a performance fix. Master-plan §14.25 closes that candidate and selects a
comparative-claim decision before further campaigns. Production remained frozen.
The newly identified fixed-resume projection-clone allocation-site gap is recorded
separately as open; outer reservation and observed resource ceilings remain, so
the report does not promote it into an unobserved corruption claim.
