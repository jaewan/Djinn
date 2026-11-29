# Resident tensor sharing pilot

Read [PLAN.md](PLAN.md) before interpreting results. This measures independent
clients, actual production Djinn tensor RPC, and two native references. It does
not qualify whole-card capacity, arbitrary PyTorch, or cross-host use.

Run from the repository root with the qualified A40 Python environment:

```bash
PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
flock -n -s /tmp/djinn-resource-locks/host-performance.lock \
flock -n -x /tmp/djinn-resource-locks/gpu0.lock \
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B \
  -m OSDI_Evaluation.shared_tensor.run --output artifacts/shared_tensor/new_cell \
  --clients 4 --turns 8 --kind mm --size 512 --period .1 --slo 1
```

The output directory must be new. `--arms` specifies execution order; rotate it
across repeats. `--period 0` is a burst of dependent turns. `--stagger .025`
offsets client arrivals; `--private-weights` disables sharing. `--device cpu
--arms central independent` tests native harness plumbing without CUDA. Do not
compare CPU cells to GPU cells. No automatic retry or mutation replay occurs.

Each arm saves raw events and a report; Djinn also saves its owned worker log,
deployment limits and registered-owner inventory. The root saves the workload
contract, source hashes/archive and source-change verdict. The parent does not
initialize CUDA. Child native processes use actual separate CUDA contexts;
central/Djinn application clients assert that CUDA remains uninitialized.

Full output receipt ends response latency. A second endpoint includes temporary
retirement and terminal parking, so arms with different response/parking order
remain comparable. Setup includes two
warmups; setup failures invalidate the cell and every expected turn remains in
the denominator. The fixed-program central baseline uses local pipes, not the
Djinn wire protocol, and supplies fewer safety guarantees. Process memory from
`nvidia-smi`, tensor backing, and PyTorch allocations are distinct quantities.

The reducer calls `dispatched - due` **client dispatch lag**. Clients are
closed-loop, so a previous response can delay the next dispatch; this is not a
worker queue measurement. `completed - dispatched` is **client-observed RPC
latency**, not worker service time. Djinn also writes process-local profiles for
guard wait, operation, D2H, parking, supervisor and transport spans when
`--profile` is supplied to both client and external worker. Profiling performs
small synchronous event writes, so acquire separately paired diagnostic and
unprofiled performance cells; do not publish profiled latency as the primary
result. Join
split-host directories after acquisition without comparing clocks:

```bash
python -m OSDI_Evaluation.shared_tensor.reduce_profile \
  CLIENT_CELL/djinn/profile WORKER_CELL/profile \
  --output CLIENT_CELL/djinn/profile_joined.json
```

Current pilot matrix is synthetic. Identity matrices avoid cross-device
rounding differences while using dense matmul dispatch. Small samples qualify
the harness, not stable p99s, throughput ceilings, or general application gains.
The cell's `passed` flag is a correctness/cleanup gate, not an SLO verdict; use
`slo_completed / offered` for the latter. The pilot aborts a cell on client
failure and counts the remaining work as missing. Sustained overload/fairness
qualification requires a later driver that continues unaffected clients.

Atomic phases declare the selected output size from client metadata. The worker
validates it against the live handle before mutation; the supervisor uses it for
bounded response admission. Small-output phases can therefore share delivery
capacity without weakening worker host or supervisor response accounting. GPU
execution remains serialized. Because the default phase has terminal `park`,
`--atomic-phase` requires `--idle-clients` to equal `--clients`. Use the
ordinary grouped route plus explicit parking for mixed active/idle cohorts.

The opt-in `--retain-phase` route instead combines group execution, full output
snapshot and retirement of newly captured symbols in one negotiated phase. It
preserves original handles and dependency residency, with the same separate
parking obligation for idle clients. It requires `--arms djinn` and cannot be
combined with either atomic-park flag. Compare dispatch through cleanup and
terminal placement as the primary endpoint; output receipt alone excludes
legacy release work. Campaign reduction labels this variant `djinn_retain`
separately. See the [phase contract](../../docs/REMOTE_TENSOR_PHASE_TRANSACTION_20260919.md)
for ownership, failure and capability semantics.

For a split deployment, use an isolated experiment network or SSH port
forwarding. These launchers are experiment services, not public network
endpoints. Binding through a tunnel avoids exposing either protocol:

```bash
PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B \
  -m OSDI_Evaluation.shared_tensor.serve \
  --output artifacts/shared_tensor/worker --host 127.0.0.1 --port 47891
```

The external launcher selects and records `managed-tensor-v1`; its profile name
is included in the worker contract hash. External clients negotiate that named
profile in OPEN before uploading tensors. Owned local pilot workers retain their
historical compatibility default.

Run the client harness with `--arms djinn --djinn-address WORKER:47891
--deployment-profile managed-tensor-v1` and the
launcher's printed `--worker-source-sha256 HASH` and
`--worker-contract-sha256 HASH`, using a separate new output directory. These
are recorded out-of-band checks: the client refuses a mismatch before
connecting, but does not negotiate hashes with the server.
The launcher records a final `status.json` on SIGINT or SIGTERM; retain both
sides' artifacts.
Cross-host clocks are not compared: client latency and worker-local spans use
elapsed monotonic time on their respective machines.
The optional client-host `nvidia-smi` observation may be unavailable on a GPU-free
host. It is labeled as local telemetry and cannot prove remote GPU execution;
retain worker-host PID/device/UUID evidence separately.

The cross-host native control has a separate fixed-program TCP launcher. Its
ready record prints both hashes required by the client:

```bash
PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B \
  -m OSDI_Evaluation.shared_tensor.central_serve \
  --output artifacts/shared_tensor/central_worker --host 127.0.0.1 --port 47892 \
  --clients 8 --size 512 --kind inplace_add --device cuda:0 \
  --host-bytes 67108864
```

Run the client with `--arms central_tcp --central-address WORKER:47892`, the
printed `--worker-source-sha256`, and the printed
`--central-contract-sha256`. The control owns one GPU process, shared immutable
backing, private mutable state, parking, and full-output transfer. It uses
Python's authenticated multiprocessing TCP framing and is intended for a
trusted experiment network. It carries pickle messages and uses an evaluation
key embedded in the source, so authentication is not a security boundary. It
does not implement Djinn's tensor API, admission
contract, request outcomes, or lease semantics. It isolates the ordinary
benefit of centralized GPU ownership and the cost of TCP/full-payload transfer.

For mixed active/idle execution, add `--idle-clients 2 --idle-period .5
--initial-idle 3 --survivor-check` to a four-client cell. The selected clients
park private state between turns; shared weights park only if all owners idle.
Set `--idle-clients 4` for the all-idle control. Native references use joined
pinned-host copies and restore the same retained values before execution.
Initial and final barriers verify exact resident/parked bytes; the survivor
check closes owner zero before extra untimed updates in every remaining client.
Host limits apply to these copies, but workspace/device pressure limits are not
matched unless the external server owns the ballast described below. Phase
results without that ballast qualify state preservation, not density.

`--sequential-admission` admits, warms, and applies the selected initial
placement to one owner before admitting the next. It supports mixed cohorts:
idle owners park before the following admission, while active owners remain
resident. This prevents an unintended all-resident setup peak from deciding a
steady mixed-residency capacity cell. The active resident set must still fit.
Use `--dormant-clients K` to keep the first K idle owners parked throughout the
measured interval; they retain state but do not contribute offered turns. A
bounded `--survivor-check --survivor-count 1` can then restore one dormant
owner after another owner closes, without turning the density cell into an
all-client request burst.

For a pressure cell, give the same `--gpu-budget-mib` and
`--gpu-reserve-mib` to the external server and client commands. The server owns
the ballast for its full lifetime and includes the envelope in its configuration
hash; the client records the expected contract and does not allocate local
ballast. Preserve `pressure_initial.json` and `pressure.json`. Run only under
the exclusive GPU lock on an otherwise idle card.

Every side writes `network.json` with addresses, links, routes and a client-side
ping sample. Also retain a separately collected bidirectional `iperf3` record,
GPU/CPU model, CPU governor and NIC offload configuration for publication runs;
the harness does not start an unauthenticated bandwidth server automatically.

## Frozen cross-host campaign

Create the prospective five-repetition plan before provisioning a peer:

```bash
python -m OSDI_Evaluation.shared_tensor.cross_host_campaign create \
  --output artifacts/shared_tensor/cross_host_plan --repetitions 5
```

`RUNBOOK.md` in that directory contains the counterbalanced acquisition order
and server/client wrapper commands. Each acquisition starts a fresh worker. The
client wrapper refuses source or configuration hashes that differ from the
frozen plan. Copy the complete plan directory to both hosts and extract its
`source.tar.gz` over the same compatible base checkout on each machine; the
archive is a measured-source overlay, not a dependency or environment bundle.
Pipe the server wrapper's stdout through `tee ready.json`; its
first and only JSON line is the ready record consumed by the client wrapper.
After copying both hosts' artifacts into
`ROOT/ACQUISITION/{server,client}`, one command checks completeness, joins
diagnostic spans, and writes the final table:

```bash
python -m OSDI_Evaluation.shared_tensor.cross_host_campaign reduce \
  --plan artifacts/shared_tensor/cross_host_plan/campaign.json \
  --root ROOT --output ROOT/reduced
```

Measured traffic is framed application traffic between the two endpoints. It
includes lease renewals for Djinn and exact Python-connection frames for the TCP
control, while excluding TCP/IP headers and authentication setup. Counters are
snapshotted after warmup/idle preparation and before final cleanup.

For shared-state onboarding, combine `--matched-onboarding`,
`--shared-capability-onboarding`, and `--sequential-admission`. Client zero
uploads and verifies the immutable bytes once. The coordinator delegates the
returned opaque, worker-generation-bound capability to later independent
clients, which upload only private state. The centralized TCP control follows
the same one-publication/remaining-attachments contract. Capabilities do not
retain backing; final-owner release revokes them. Campaign event logs remove
the live token before writing artifacts.

After primary acquisition, start a separate Djinn worker with a two-second
lease and run `cross_host_faults` from the client host. It qualifies orphan
expiry, ambiguous committed-response loss without replay, and control-plane
liveness during a slow 16 MiB consumer. These are correctness controls and are
never pooled with performance results. Run `worker_shutdown` separately: after
the client prints `READY_FOR_WORKER_SHUTDOWN`, terminate the owned server and
retain the client's bounded failure-detection record. Do not combine that mode
with the three automated modes because it intentionally destroys their worker.
