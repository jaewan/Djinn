# Parallel implementation and merge — 2026-09-09

Authority: master plan §§14.46–14.47 and the owner's parallel-work instruction.
The full contract remains `model_readiness/WHITEBOX13B_WORK_ORDER_20260909.md`.
This is the CPU preparation milestone, not an actual-13B qualification.

| Lane | Exclusive files | Deliverable |
|---|---|---|
| Scope/input | `protocol.py`, `prepare.py`, their uniquely named tests | Prospective tiny/actual scope, local input and resource validation, honest launch refusal |
| Acquisition | `acquire.py`, `adapters.py`, acquisition/flow tests | Five-cut 40-layer tiny execution; real adapter seams; explicitly modeled transport |
| Independent reduction | `reduce.py`, reducer tests/fixtures | Independently derived expected behavior and mutation-sensitive reduction |
| Main | Package initialization, `run_cpu.py`, integration tests, this record | Interface review, combined execution, source/evidence custody, acceptance |

The implementers agree the scope/report schema before coding. They do not edit
one another's files, runtime, frozen helpers, original captures or manuscript.
Main integrates only after handoff and then runs the complete focused package.
The reducer may not import acquisition or Djinn execution helpers. Positive
fixtures precede mutations; tiny, fake-transport and physical GPU observations
must remain distinct.

Merge gates: a fresh captured source boundary; the entire five-cut case matrix;
independent numerical/trace reduction; negative-control discrimination;
unavailable actual checkpoint/input/resource prerequisites still refusing; no
runtime drift. No full-repository suite is needed for these new helper files.
Checkpoint downloads, software installation and cloud acquisition are not part
of this package. Do not convert a readiness PASS into a timing or paper claim.

Resource scheduling: concurrent bounded CPU work is allowed. `na1` may host
memory-bounded functional GPU checks only after checking environment and peer
headroom. Existing peer processes are never terminated. Performance comparisons
remain on the idle local A40 under the unchanged exclusive GPU guard, with our
CPU test activity paused during acquisition. Using both GPUs is optional when
the current tasks are CPU-only or their model inputs are unavailable.

In parallel main investigates the common worker execution cost using the
completed R9-AC controls. A diagnostic result must identify a specific cause
before selecting a runtime optimization; no speculative decode-loop rewrite.
