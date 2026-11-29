# Source qualification rosters

The named rosters are bounded correctness gates for the current source. They
require Python 3.11 and torch 2.8; CI selects CPU wheels or cu128 wheels explicitly.
The `requirements/ci-*.txt` files constrain selected direct dependencies. They
are not complete transitive locks, and the replay constraints remain a historical
environment record. CI logs determine whether a new clean installation actually
works; an existing full environment passing tests does not prove a clean solve.

`server-cpu.txt` lists source tests and installed-package smoke tests. CUDA is
hidden and model downloads are disabled. Client installation has its own lane:
install the package without server dependencies, set `DJINN_IMPORT_MODE=managed`
before importing it, then run `scripts/qualify_cpu_client.py` under Python `-I`
from a foreign working directory. That gate requires a real CPU torch wheel and
checks factory identity, CUDA initialization and the server import boundary.

Run a roster with `python -B scripts/run_qualification.py server-cpu`. Every
roster must complete at least one test, with no failures, errors, xfails or skips.
The runner removes stale reports before launch. New audit regressions belong in
these explicit rosters; the full historical test tree remains a separate scope.

`gpu.txt` exercises the public supervisor/worker, a CUDA-hidden client and real
device completion/lifetime. `gpu-legacy-fixtures.txt` additionally exercises tiny
model/KV transitions using retained evaluator fixtures; it is reported separately.
Neither downloads a model. `gpu-concurrency.txt` selects actual outstanding work
and cancellation schedules for racecheck and synccheck. `scripts/run_gpu_ci.sh`
requires real CUDA and compute-sanitizer, runs these rosters, and runs memcheck
with descendant instrumentation (`--target-processes all`). Set
`COMPUTE_SANITIZER=/absolute/path/compute-sanitizer` when it is not on PATH.
Missing tooling and skipped hardware tests fail qualification. Sanitizer coverage
complements exact value and lifetime assertions; racecheck/synccheck are not a
general detector for Python owner/lease ordering or all CUDA global-memory races.
The GPU runner is for a reserved device and is not a latency benchmark.

The October 29 source gates add selected-device/nondefault-stream completion,
cross-stream persistent snapshots, borrower retirement, and fused read-only
observation custody. Deliberately omitted joins/fences must produce an actual
pending-work observation; their negative controls retain/join test-owned work
before teardown. The observation witness queues work after blocking D2H so the
copy cannot mask a missing terminal fence. CPU fault controls also cover partial
packing followed by unknown completion. A single A40 qualifies these schedules,
not real transfers between multiple GPUs; distinct-device selection has synthetic
controls only.

Retained-phase controls additionally cover negotiated execute/snapshot/retire
boundaries, exact original aliases and versions, and physical temporary release
with cyclic GC disabled. CPU controls deliberately retain completed worker
outcomes and cancel after joined work; known completion must release unpublished
results, while an unknown fence retains them and their charges. Actual CUDA
controls exercise both retirement modes, pending-work cancellation and failed
snapshot joins. A passing ordinary GPU run alone is insufficient: the same
physical-retirement assertions also run under memcheck.

`archived-evidence.txt` intentionally remains opt-in. Hydrate the referenced
sealed `artifacts/` receipts and run it separately with the same runner. Its
absence or failure is an archive qualification failure; it must not be silently
passed, removed, or confused with current source correctness. Existing historical
dependency-contract tests retain their receipt assertions outside the fresh CI
roster; current dependency installation is checked by the lane constraints and
`pip check`.
