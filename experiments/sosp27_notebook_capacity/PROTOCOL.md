# Fixed-budget notebook capacity: development protocol

Status: **development pilot complete; confirmation remains closed.** The approved plan
calls for development on December 12–18 and permits at most 7,200 A40 seconds,
including the native solo-rate measurement, correctness controls, failed
attempts, startup, drain and teardown. Confirmation has a separate 21,600-second
cap and remains closed until every gate below is met. The sealed document and
video sets are not inputs to this notebook study.

The [witness ledger](qualification-witness/gpu-time.jsonl) and
[notebook-development ledger](pilot-development/gpu-time.jsonl) both count
against that allowance. Their recorded terminal entries include teardown and
remaining GPU owners. Every future acquisition must account for both ledgers
as well as its own failures and teardown.

## Question and systems

Run the three published Patchscopes grids in the frozen
`worker_grid_a40/oracle.json` on a CPU-only IPython frontend on a401 and one
FP32 GPT-2/GPT-2-medium A40 worker on a402, using the previously qualified
exact full-forward outputs. Model configurations, source/target tokens, layer
pairs, donor position and readouts come from that oracle, not from the arrival
generator. The intervention grid is scientific work; the generated arrivals,
peer prompts and deadlines are study choices, not measured human behavior.

The candidate is a single pinned Djinn build with retained prepared recipient
cuts. The same build's release control discards only those cuts after display;
it keeps the exact same donors, versions, numerical settings, scheduling and
other state. The retained arm uses one checked keep RPC where the control uses
one discard RPC, so each makes the same number of timed model RPCs. An ensuing
full inspection must trace `prepared_recipient=true` in the retained arm and
`false` in the release arm, and both must match the independent full tensor.
The native comparator is the existing specialist remote PyTorch worker with
the same models, grids, declared hints, outputs and memory limit. Native may
cache, share, memoize or precompute exact results. All preparation, kept memory,
precomputed and unused work, responses, failed offers and cleanup are charged.
Both Djinn arms use the same grouped display and scheduling configuration;
native may use its own optimized scheduling and transport.

Every worker sets the 4 GiB PyTorch allocator limit. Record actual GPU
process, allocated and reserved peaks, device-wide samples, CPU process RSS,
host samples and application-wire bytes in each direction; distinguish
measured values from unmeasured partial transmissions. Host process RSS is
summed and may count shared pages more than once. The same published
grids recur, so any later inference is over fresh demand for these applications,
not over a sample of all notebooks.

## Offers, clocks and outcomes

First measure native solo complete-workflow rate with both models warm, using
balanced repetitions of all three grids. A complete solo cycle includes the
fresh donor/recipient preparation, display, full inspection, close and their
frontend communication. Rate is cycles divided by elapsed cycle time, not a
kernel-only rate. Freeze the measured rate and generate paired schedules at
0.5, 1.0 and 1.25 times that rate, with **1.0 primary**. Fresh demand schedules
are independently generated per worker block, fixed before the first arm and
identical across the three arms in that block. Rotate and reverse arm order.
After the resized bring-up, the development pilot uses four independent paired
worker/schedule blocks, 15 seconds of offered arrivals per load, four-second
drain gaps, and the framework claim as its prespecified power target. Pilot
arrival seed 77421 and the development-only peer pool are distinct from the
bring-up schedules. Confirmation inputs and seeds must be freshly generated;
the already used peer-oracle rows cannot be represented as unused inputs.

An offer registers the grid preparation/display, its independently submitted
peer at offer +25 ms, and the later full inspection at offer +1 s **before any
dispatch or dependency wait**. A notebook has 2 s from each intended cell
offer, and the peer has 250 ms from its own intended offer. If a dependency is
unavailable, record the offer and failure, never shift the intended time.
Every offered workflow remains in the denominator, including frontend pool
refusals, worker refusals, late replies and skipped inspection. Successful
work requires exact display, exact full inspection after peer completion,
exact peer output and successful closes, each by its applicable deadline.
Retain the intended time, actual send, result, completion, error and close
receipt for each operation. A wrong version, false receipt or unknown GPU
completion is a hard stop for scoring rather than a normal miss.

Provision at least 64 independent Alice kernels and 32 peer kernels for the
pilot. A client-pool refusal is still counted but invalidates pilot
qualification: it would prevent the study from identifying GPU capacity. A
small 16-kernel-per-role bring-up exposed this problem, so those data are
retained as diagnostics and must not be used to select the claim or estimate
power. Only one representative kernel per role warms the worker; all
participants otherwise use the same startup and model-registration policy.
The first enlarged-pool attempt hit the CPU controller's 1,024-descriptor
soft limit before registering any offer. It is retained as a failed, charged
attempt. The controller now raises its own soft limit within the host's hard
limit before starting any kernels and fails if that limit cannot be obtained.
After one client has registered each model, kernel port selection and binding
are serialized, while up to eight frontend initializations may overlap. All
startup remains charged and the same rule applies to every arm. An earlier
parallel-bind attempt collided on an ephemeral port before any pilot offer;
its failed acquisition and teardown are included in the development ledger.

Report offered and completed exact workflows per GPU-hour, peer p95 including
refusals as infinite latency, GPU and host memory, wire bytes, plus admission
and transfer traces. The denominator includes startup, qualification,
controls, failed work and drain; when multiple loads share a worker, state a
prespecified allocation of shared overhead rather than reporting only active
service time. Never subtract timestamps from different hosts. Inspect both
individual workload and peer distributions, not only an aggregate.
For equal-duration load phases the development analyzer allocates one third
of each worker's complete reservation to each phase, including that worker's
startup, guards and drain. It reports this convention beside the numbers;
the resident-chat guard is specific to the Djinn arms, so those per-arm
development rates include different control costs.

## Pilot and confirmation gate

The pilot must first demonstrate all three implementations, exact outputs,
donor-version/retention and release/recomputation traces, successful closure,
one-RPC lifecycle parity, open-loop offer logging, and memory/transfer
measurements. Include a separate, exact resident-chat latency guard on the same
worker during the competing grid. No pilot can release confirmation without
that guard and independent paired worker/schedule blocks.

Use independent worker/schedule blocks as the unit of uncertainty. For the
framework claim at the primary load, require one-sided 95% lower bounds on the
paired joint-success difference above +0.05 versus release and above −0.05
versus native; the one-sided upper bound on peer p95 slowdown versus release
must be at most 10%, including resident chat. For a performance-lead claim the
native lower bound must exceed +0.05, with the same peer guards. A lead may be
attributed to retention only if the release comparison supports it.

Before confirmation, use pilot *block-level* outcomes and total acquisition
times to choose a feasible block count under six A40 hours. Project the joint
probability of meeting every chosen claim and guard (not merely each in
isolation); fewer than 80% projected power, an unmeasured guard, a degenerate
zero-variation estimate, or a mechanism effect too small to establish a
useful completed-work difference leaves confirmation closed. For the selected
framework claim, a pilot point difference of at most five percentage points
against release triggers a stop without a power simulation; it does not by
itself establish that power is zero. Include
independent worker startup, qualification, controls, failures, and teardown in
the cost model. Freeze commits, oracle hashes, scorer, fresh independently
generated schedule seeds, unused peer inputs, exclusions, loads and block count
before opening confirmation. Do not adapt confirmation after seeing outcomes.

After confirmation, report inconclusive intervals as inconclusive. Submission
also requires peer protection and an independently reproduced figure. The
internal readiness decision is January 22, 2027; official venue deadlines are
unset until the SOSP 2027 call is available.
