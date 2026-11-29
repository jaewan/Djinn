# First H100 replay: portability prepared, checkpoint access blocked

No actual-model inference, numerical qualification or pilot ran. The materializer
refused before network access because the local project credential lacks the
named `HUGGINGFACE_API_KEY`; standard HF token/environment/cache locations were
also absent. The owner was asked for an authorized local credential or verified
cache path. No credential values were printed or captured. This is a preparation
record, not an H100 performance result or an inherited A40 qualification.

Starting checkout and remote `asplos-resubmission` both matched
`655ecab8fe017347d7990b74edc53826d0bff534`; the starting tree was clean.
Implementation commit: `6f6a2bfd16adb52a6196ee35d90e233b8f1ede77` on the local
short-lived branch `h100-first-replay`. This result record is a subsequent
documentation commit. Neither integration/main nor the remote was modified.

## Hardware and storage

- NVIDIA H100 80GB HBM3, UUID `GPU-5bc75ea5-1684-b170-75cc-24e62f75f293`.
- Driver `580.178.04`; driver reports CUDA capability 13.0, wheel runtime 12.8.
- 81,559 MiB total, 81,079 MiB free and zero used at initial census; MIG disabled.
  Initial and closing compute censuses empty. No peer processes terminated or
  driver/MIG settings changed. Census/exclusive locks do not reserve hardware
  against unrelated users; recheck before every GPU role.
- Intel Xeon Platinum 8481C, 26 logical CPUs; approximately 230 GiB RAM,
  227 GiB initially available, no swap.
- Root had only 31 GiB free. Existing `/dev/nvme1n1` (402,653,184,000 bytes),
  unmounted with no detected filesystem signature, was provisioned as ext4 at
  `/mnt/djinn-replay`. UUID `e920e071-90ee-4862-a010-d951bedfc34d`.
  About 343 GiB remained after installation. `/dev/nvme2n1` was untouched;
  no infrastructure purchased. No fstab change was made: remount after reboot
  if needed, without reformatting. This is local storage, not a remote backup.

Raw metadata is in `/mnt/djinn-replay/artifacts/initial-preflight/` (also retained
under checkout `artifacts/resubmission/h100_first_preflight/`).

## Environment and changes

Isolated environment: `/mnt/djinn-replay/venv`, CPython 3.11.16 (uv-managed),
torch `2.8.0+cu128`, torchvision `0.23.0+cu128`, Transformers `4.44.2`.
All 23 direct pins in `requirements/replay-py311-cu128.txt` match exactly;
`uv pip check` accepts all 65 resolved packages. Exact transitive versions:
`/mnt/djinn-replay/artifacts/environment-freeze.txt`; direct-pin verification:
`environment.json`. The broad historical requirements were not installed.

The exclusive launcher requires explicit host cache/lock paths and GPU UUID,
refuses foreign work or MIG, bounds queries/timeouts, records failure receipts,
and cleans up surviving owned descendants. The overhead cache fallback now
uses the active host's HF cache settings. H100 preparation verifies live
hardware/RAM/disk and derives bounded VMU ratios. A new CPU-only functional audit
wrapper seals the existing independent reducer with the native/scope bindings
required by timing admission. Runtime, numerics, input construction, output
endpoint and historical receipts were not changed.

Fresh CPU resource receipt:
`/mnt/djinn-replay/artifacts/h100-resource-preflight.json`. Its modeled Text,
Data and Stack capacities are 27,917,287,424 / 3,221,184,958 / 2,147,456,638 bytes.
These are calculated values, not measured allocation peaks. The envelope retains
26/3/2 GiB Text/Data/Stack ceilings, 38 GiB observed device limit plus 4 GiB free
headroom, 64/4 GiB worker/client host limits and 32 GiB evidence per capture.
Preparation additionally requires 72 GiB available RAM and 96 GiB free evidence
disk after materialization. Asset-dependent scope/resource receipts remain absent.

## Commands and checks

Executed installation used `uv` to create the isolated environment and resolve
the documented exact pins; tool/Python/installation logs are under the artifact
root. Equivalent recorded commands (from `/home/jaewan/Djinn`):

```bash
UV_PYTHON_INSTALL_DIR=/mnt/djinn-replay/python uv python install 3.11
UV_PYTHON_INSTALL_DIR=/mnt/djinn-replay/python uv venv --python 3.11 /mnt/djinn-replay/venv
uv pip install --python /mnt/djinn-replay/venv/bin/python torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python /mnt/djinn-replay/venv/bin/python -r requirements/replay-py311-cu128.txt
uv pip install --python /mnt/djinn-replay/venv/bin/python --no-deps -e .
```

`uv` is `/home/jaewan/.local/bin/uv`; installation used
`TMPDIR=/mnt/djinn-replay/tmp` and `UV_CACHE_DIR=/mnt/djinn-replay/cache/uv`.
The environment's absolute `bin/python` was used for all subsequent commands,
with `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, and
`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1` for CPU checks.

| Check | Result | Log under `/mnt/djinn-replay/artifacts/` |
|---|---|---|
| `python -B scripts/replay_source_packet.py smoke-checkout` at implementation commit | clean; 15 entrypoints, 167 verified source imports; CUDA uninitialized | `smoke-checkout.log` |
| Exact five-file focused command from REPRODUCING.md | 73 tests + 31 subtests pass | `focused-checkout-tests.log` |
| `python -B -m pytest -q -p no:cacheprovider --import-mode=importlib tests/test_exclusive_replay_guard.py` | 10 tests + 2 subtests pass | `guard-tests.log` |
| Same pytest flags, both `whitebox_13b_actual` and `whitebox_13b_timing` directories | 200 tests + 170 subtests pass | `focused-qualification-tests.log` |
| Same flags, final `whitebox_13b_actual/test_prepare_h100.py` after adding 42-GiB free-device refusal | 13 tests pass | `profile-tests-final.log` |

No full suite ran. These counts overlap and are not additive unique test counts.
Pinned pynvml emits a deprecation warning; no dependency substitution was made.

The materialization attempt was:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HF_HOME=/mnt/djinn-replay/cache/huggingface TMPDIR=/mnt/djinn-replay/tmp \
  /mnt/djinn-replay/venv/bin/python -B -m OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.materialize_13b \
  --credential-file /home/jaewan/Djinn/.api.json \
  --cache-dir /mnt/djinn-replay/cache/huggingface/hub \
  --out /mnt/djinn-replay/artifacts/download_v1
```

It exited 1, retained in `download_v1.log`; no download receipt directory was
created because credential validation precedes its creation. No weights were
downloaded or loaded. Requested checkpoint identity remains
`meta-llama/Llama-2-13b-hf` at
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`. Fresh checkpoint/input hashes cannot
be reported until those pinned files exist. The unchanged input construction is
BOS1 plus the frozen paragraph IDs repeated/truncated to 2047 further tokens;
the donor changes only the last ID modulo 32000. No substitute input was made.

## Outstanding gates

`prospective-plan.json` records cut10 control, cuts 1/10/20/30/39, the complete
`[1,2048,32000]` FP32 CPU-client endpoint and one conditional three-arm pilot.
Its raw output storage figure is an estimate, not an acquisition inventory.
`completion-preparation.json` records the blocker and unpassed GPU gates.

After authorized checkpoint access is supplied, follow
[`docs/H100_FIRST_REPLAY.md`](../../docs/H100_FIRST_REPLAY.md): pinned payload/input
preparation, short native/public control and independent audit, all-five-cut
functional matrix and audit, then recompute/retained/Djinn timing qualifications.
Only all three accepted source-bound admissions permit the single ordered pilot,
with each arm's complete cut10 warmup and common endpoint. No such admission
exists yet. No campaign command or performance claim is issued by this record.
