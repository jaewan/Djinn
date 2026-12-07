# Djinn

Djinn is a research prototype for GPU-free Python clients whose admitted tensor
operations and persistent GPU state live on shared workers. The implemented
managed route provides explicit sessions, shared immutable backing, isolated
private mutation, alias-aware storage, and parking/restoration under request and
lease ownership.

This branch holds the implementation, its tests and the evaluation harness only.
Experiment results, plans and design records are kept outside the repository.

## Supported scope

The `managed-tensor-v1` profile uses explicit remote sessions and an admitted
operator subset. GPU execution is serialized; completed response delivery may
overlap later work. The `model-v1` profile is a separate model execution route.
Their guarantees do not automatically compose into an arbitrary PyTorch program.

Managed tensor state supports float32, int64 and bool, explicit handle release,
and bounded retained storage. Autograd, arbitrary Python state, general custom
operators, transparent remote garbage collection and durable worker recovery are
not qualified. A failed completion fence can require worker restart.

```python
import torch
from djinn import RemoteTensorSession

with RemoteTensorSession("127.0.0.1:5556",
                         expected_profile="managed-tensor-v1") as session:
    value = session.tensor(torch.arange(8, dtype=torch.float32))
    result = value + value
    assert torch.equal(result.materialize(), torch.arange(8) * 2)
```

A worker on a GPU host can be started using the documented profile:

```bash
python -m djinn.server --host 127.0.0.1 --port 5556 --profile managed-tensor-v1
```

Use a trusted experiment network or the existing SSH forwarding setup. This
prototype is not a qualified service for arbitrary untrusted Python programs.

For an explicit managed-only client, set `DJINN_IMPORT_MODE=managed` before the
first Djinn import. This preserves native Torch factories and conversion methods.
The default `compatibility` mode retains historical automatic interception;
`djinn.enable_compatibility()` enables it explicitly and idempotently when needed.
Shape-cache warmup is optional and does not run during import.

Managed observations use writable, independently owned response storage. A live
output may retain its complete bounded receive frame; it never aliases worker
state or a later response. Host admission includes logical output, descriptor
metadata, transient copies and applicable terminal parking.

## Placement-aware model reads

Start a model worker with `python -m djinn.server --profile model-v1-placement`.
It advertises the `model-v1` wire contract and reports its serving profile and
effective placement settings in `GET_CAPABILITIES`. Supply device and host
budgets for the deployment. The profile enables resident layer scratch,
ticketed host reads with prefetch, versioned transient patches, deferred capture
restore, allocator-based text admission, and a bounded 400 ms memory wait.

A client can call `ModelStepClient.read_logits(model, kv_version, suffix_ids,
patches=patches)`. Each patch names its session, stored activation and expected
version. The worker selects the path under the session hold and validates the
actual source again before execution. The response identifies the KV version,
applied activation versions and `probe_kv_mode`. Explicit parked and joined
requests remain available for comparisons. A joined repark failure returns
`PARKED_PROBE_REPARK_FAILED` with no output. Its `metrics.parked_probe.repark`
contains the phase result, including the independent KV and capture outcomes.
A confirmed KV park also supplies `metrics.parked_probe.ticket`. After a lost
reply, the session owner can repeat `SIGNAL_PHASE(IO_WAIT)` and use the
confirmed ticket even when the capture tier is full.

Run the Djinn benchmark with `--step-mode auto` to use the serving profile.
In the H2 fixed-arrival driver, `--mode auto` and `--mode profile-forced`
use the same worker configuration and compare neutral and client-routed reads.
The `forced-stock` arm reproduces the earlier H100 policy with stock resident
KV for clean capture.

## Repository layout

| Path | Purpose |
| --- | --- |
| `djinn/` | Client, worker, wire, ownership, placement and compatibility code |
| `tests/` | Runtime and protocol regression checks |
| `bench/` | Trace generator (`workload/`), Djinn and baseline runners (`runners/`), scoring (`analysis/`), H2 replay (`h2/`), placement studies (`experiments/`) and tests |
| `scripts/` | The three scripts CI calls |
| `requirements/` | Qualification environment constraints |

The harness runs from `bench/` (`python -m workload.generate ...`,
`python -m runners.djinn.runner --source <repo root> ...`). Models are read from
`~/.cache/huggingface/hub`. Optional environment: `DJINN_BENCH_TEXT` (prose files
for `--real-text` traces), `CUDA_CHECKPOINT` (the cuda-checkpoint binary for the
swapping baseline), `VENV` (the vLLM + LMCache environment for
`bench/composition/serve_vllm_lmcache.sh`). Write run outputs outside the
repository or under an ignored `runs*/` directory.

### Activation patching and mixed-workload placement

The H2 runner compares Djinn and native on the same stateful activation-patching
trace. From `bench/`, the following commands generate the 7,168-token study
traces, compute independent reference outputs and qualify six modes on two
tenants. The preflight requires an idle GPU and a cached Llama-3-8B snapshot.
Set `PYTHON` if the worker interpreter differs from `python3`.

```bash
export H2_EVIDENCE="$PWD/runs_h2"
python -m h2.prepare_traces --out "$H2_EVIDENCE/traces"
bash h2/locked.sh bash h2/preflight.sh
```

`python -m runners.h2_followup --help` lists the additional native layer
baseline, resident layer scratch, combined parked-read and scratch mode, and
fixed-arrival switch. To regrade a completed five-seed fixed-arrival campaign,
point `H2_EVIDENCE` at its results, traces and oracles and run
`python -m h2.confirm_fixed`. The historical comparison uses a 363.74 ms
deadline derived from the A40 isolated run. A fresh H100 run with that
deadline measures performance at the same service target.

The mixed SAM–Llama study runs both adapters under one device owner. Its
private KV append pilot compares dense and spare-slot layouts. From `bench/`,
`python -m experiments.sam_llama_placement.run_kv_layout_probe --list`
prints the 64 cells. Use `--check --baseline DIR --manifest FILE` to verify
the device, weights, inputs and calibrated study files before timing. Set
`DJINN_SAM2_ASSETS` for the SAM checkout and checkpoint, and
`DJINN_LLAMA_SNAPSHOT` for a relocated copy of the pinned Llama snapshot.
Each GPU model needs its own calibration and reference outputs.

The shared-backing study adds VGG retrieval to SAM and Llama. Its queue can
run the local, joint and deadline-utility policies. From `bench/`, the launcher
`experiments/backing_actions/run.sh` takes `DJINN_BACKING_BASELINE`,
`DJINN_BACKING_MANIFEST` and `DJINN_BACKING_CORPUS` from the evidence set.
`study --utility` selects the four-block comparison of joint scheduling
against deadline utility. Use the same switch with
`python -m experiments.backing_actions.grade` to check its paired blocks.
For archived A40 runs, the original `experiments/backing_actions/frozen.json`
is in commit `36502af` for the primary comparison and `caa88aa` for utility.

## Setting up a new GPU machine

1. Install the worker environment: `pip install -e ".[server,dev]"`
2. Download the models into `~/.cache/huggingface`: Llama-3-8B for the
   benchmarks, and gpt2 for the GPU probe test.
3. Set the environment:
   - `DJINN_BENCH_TEXT`: one or more prose files, separated by `:`. The
     workload generator draws its real-text prompts from these and stops with
     an error if the variable is unset.
   - `CUDA_CHECKPOINT`: the path to the `cuda-checkpoint` binary, if it is not
     on `PATH`.
   - `VENV`: the vLLM + LMCache environment, only if you use
     `bench/composition/serve_vllm_lmcache.sh`.
4. Check the install:
   - `CUDA_VISIBLE_DEVICES="" python -m pytest -q tests` should report 15
     failures, all known (listed below).
   - `(cd bench && python -m pytest -q tests runners/platform/tests)` exercises
     the harness, platform baselines and placement studies.

Known failures in the CPU suite (they also fail on `asplos-resubmission` at
37ae5e9):

- `test_close_reclaim_candidate` (5)
- `test_remote_tensor_output_repairs` (2)
- `test_declared_dependency_contract` (2): the pinned dependency
- `test_capability_policy` (2): these need a GPU
- `test_wire_transport_protocol`, `test_restore_close_shadow`,
  `test_remote_tensor_phase` and `test_exact_identity_wire` (1 each)

`test_owned_phase_ticket_e2e` is sensitive to garbage-collection timing. It can
fail when the whole suite runs, but passes when run alone.

Current qualification lanes and their exact rosters are documented in
[tests/qualification](tests/qualification/README.md). CPU-only client installation,
server CPU tests, public CUDA gates and sanitizers are separate checks. Archived
evidence assertions remain available in their own roster.
