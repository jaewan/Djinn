# Resubmission source and experiment entry point

The [H100 integration handoff](docs/H100_INTEGRATION_HANDOFF_20260910.md)
preserves the original integration instructions. For current completion and
remaining gates, use the master-plan opening and the H100/A40 integration report;
source consolidation does not qualify the merged runtime on GPU.

Use the current decision at the top of `DJINN_RESUBMISSION_MASTER_PLAN.md`.
The architecture explainer and December experiment scripts describe historical
work; they do not certify the present source or restore old performance claims.

## What a clone must contain

| Keep in source control | Keep outside source control |
|---|---|
| `djinn/`: runtime, including continuation/turnover/generation repairs | Credentials, `.api.json`, `.env`, assistant state |
| `tests/`: focused regression tests | Virtual environments, compiled caches |
| `OSDI_Evaluation/resubmission_*`: acquisition, protocols, adapters, reducers, tests and small fixtures | Raw acquisitions, tensor outputs, copied `executed_source` trees and model weights |
| `OSDI_Evaluation/capacity_rebase`: capacity tools and records | Checkpoint caches, run logs and machine-specific launch/admission receipts |
| Plan, result records, dependency pins and this guide | Large evidence backups; these must be transferred or reacquired separately |

No raw acquisition was moved or deleted by the repository-organization work.
`.gitignore` protects against accidental staging; it does **not** preserve data
against `git clean -fdx`, disk failure or deletion. Do not clean evidence-bearing
worktrees. `R9*_CUSTODY_*.json` pointers refer to separately verified, currently
same-disk backups; their absolute paths are not portable storage locations.

The local `OSDI_Paper/` directory is an independent nested Git repository, not
a parent submodule. It is deliberately excluded from parent staging. A plain
parent clone does not contain it. The 13B replay does not need that repository;
`original_roster/prepare.py` additionally expects its submitted
`Texts/Sec6_Evaluation.tex` for provenance. Obtain the manuscript separately
from the owner before that preparation, or introduce a separately reviewed
vendored/submodule arrangement. Do not stage an undocumented gitlink or publish
the local untracked reviewer file.

## Commit, push and clone are different gates

At organization start, parent HEAD was `3d4e6b7`, with 40 modified tracked files,
one tracked deletion and 1,406 untracked status entries. Many entries represent
directories, not individual files. Essential runtime and replay modules were
untracked. Parent `origin` pointed to a **local Git bundle**, not GitHub.

Do not use that historical HEAD to identify the current work. A reproducible
handoff needs reviewed source changes committed, that exact commit available
on the selected remote branch, and a fresh-checkout test of that commit. A
local PASS or evidence-backup receipt does not establish GitHub availability.
The owner has authorized the source commit. Use **`asplos-resubmission`** as the
single submission integration branch. The owner has supplied
`https://github.com/jaewan/Djinn` as the destination. Local commit/clone
verification is distinct from publishing that branch; verify the remote ref
against the exact release commit before starting an experiment.

The source-import root commit is `e90d4c6d816783aff4fb353fd629398dfafa7249`.
The clean integration checkout on this host is
`/home/anna_yoon/Djinn_asplos_submission`; use its current `git rev-parse HEAD`,
including any later documentation/source commits. The old evidence-bearing
worktree deliberately stays on its original branch and is not cleaned or reset.

There is also a history-size barrier. The existing HEAD reaches two ordinary
Git blobs of 113,383,833 and 559,937,473 bytes (reused at several artifact
paths). GitHub blocks ordinary files over 100 MiB:
[GitHub large-file policy](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
Adding ignore rules or a later deletion does not remove historical blobs.
The selected deployment arrangement is a **new root, source-only branch**, with
explicit provenance back to the preserved research tree. Its commits do not
have the old data-bearing commits as ancestors. This preserves, rather than
rewrites, the original research branch and evidence. Do not force-push, remove
tracked evidence, or migrate it to LFS without a separate decision.

Use short-lived topic branches off `asplos-resubmission` for subsequent changes;
merge qualified source there and record the exact commit in every experiment.
Do not create divergent permanent branches per GPU. Keep old captures frozen:
committing today's source does not retroactively change what an earlier run used.
Historical tests that explicitly load old Git objects or external evidence still
need the archival repository/data; this source branch is not their replacement.

`scripts/replay_source_packet.py` can inspect, export, verify and CPU-import-test
such a **preview** without committing or changing the index. It includes current
tracked/untracked source under an explicit policy, excludes credentials before
reading files, rejects several recognizable secret patterns, verifies copies,
and records that HEAD does not identify the uncommitted preview. The secret
scan is not a complete security proof. The export is not a Git clone, a backup
of raw evidence, or a successful GitHub publication.

```bash
python -B scripts/replay_source_packet.py inspect
# OUT must name a new directory outside this worktree.
python -B scripts/replay_source_packet.py export --out /absolute/new/source-preview
python -B scripts/replay_source_packet.py smoke --root /absolute/new/source-preview
```

The smoke check isolates imports and verifies every loaded Djinn/evaluation
module belongs to the preview, so an existing editable install cannot silently
supply a missing file. It does not initialize CUDA or load model weights.
The source policy also includes `state_census/` and `Evaluation/`, which existing
tests/utilities import. For an actual committed checkout, use the distinct gate:

```bash
python -B scripts/replay_source_packet.py smoke-checkout
```

That command requires a real, clean Git checkout and checks source identity
before and after CPU imports. Preview manifests describe the import snapshot,
not every later commit; use Git commit identity for a changing source branch.

The bounded CPU test command for this handoff is below. `--import-mode=importlib`
is required by the replay namespace packages and matches their existing runners.
This is not the full repository suite or a CUDA qualification.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B -m pytest -q -p no:cacheprovider --import-mode=importlib \
  tests/test_replay_source_packet.py tests/test_response_single_tensor_join.py \
  tests/state_census/test_schema.py \
  OSDI_Evaluation/resubmission_replay/original_roster/test_original_roster_service.py \
  OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/test_main.py
```

## Environment for the selected replay

The existing qualification used Python 3.11, torch `2.8.0+cu128`, Transformers
`4.44.2`, eager attention and FP16 model weights. The current direct dependency
inventory is `requirements/replay-py311-cu128.txt`. This is an observed pin set,
not a fully resolved wheel lock; a new-host install still needs verification.
Do not install the broad historical `requirements.txt` as the replay recipe:
its serving engines can change the pinned stack. Specialist baseline
environments remain separate.

For H100, keep those CUDA **12.8** wheels and use a current datacenter driver
at least **570.124.06**. Newer compatible drivers are fine; an older 12.x
minor-compatibility driver is not our recommended new-host configuration.
See [H100 environment and limits](docs/H100_ENVIRONMENT.md) for the driver/runtime
distinction, official compatibility references and the remaining hardware gates.

After cloning the owner-selected branch and checking out the recorded commit,
from that checkout's root:

```bash
python3.11 -m venv .venv-replay
source .venv-replay/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/replay-py311-cu128.txt
python -m pip install --no-deps -e .
```

These commands are a preparation recipe, not a claim that this session tested
fresh downloads or an H100 installation. Verify the installed versions before
execution. Keep credentials outside the source checkout; never pass the token
value as a command-line argument or copy `.api.json` into an evidence packet.

Run scripts from the checkout root so the `OSDI_Evaluation` namespace resolves.
Do not reuse an editable install from the A40 worktree: it can make a broken
clone import the original source and falsely pass.

## Paths on a different machine

Clone the submission branch into **any directory** and run the setup/check
commands from that clone's root. The chosen directory name is not significant:

```bash
# After the submission branch is published to this remote:
git clone --single-branch --branch asplos-resubmission https://github.com/jaewan/Djinn.git
cd Djinn
git rev-parse HEAD
```

| Path category | What to do on H100 |
|---|---|
| Source, setup and test paths | Relative to the clone. Selected runners derive the repository root from their own `__file__`; Python child processes use the active interpreter. |
| Model snapshots, cache, output directories and resource locks | Select valid paths on H100 and generate fresh scopes/receipts there. Some guards require absolute paths, but these must be H100's paths, not this developer's paths. |
| Historical result commands, source-import provenance and custody receipts | Leave their original absolute paths unchanged. They describe old executions/storage, not H100 setup commands. |
| Older machine-specific launch/preparation helpers | Not portable as-is; inspect and adapt the selected helper before its GPU qualification. |

The H100 portability follow-up adapts the selected helpers:

- `OSDI_Evaluation/resubmission_pilot/run_guarded.py` now requires explicit
  `--gpu-uuid`, `--lock-dir` and `--hf-hub-cache` arguments. Use the same lock
  directory for every cooperating launcher on the host. It retains legacy lock
  aliases alongside the UUID lock, refuses MIG/foreign processes, bounds its
  deadline and cleans up its own process group. Timing also requires
  `--exclusive-host`. Historical commands need these new arguments.
- `OSDI_Evaluation/resubmission_replay/forward_overhead/acquire.py` resolves its
  fallback from the current user's `HF_HOME`/`XDG_CACHE_HOME`/home directory;
  explicit `HF_HUB_CACHE` takes precedence.
- `whitebox_13b_actual.prepare_actual` accepts `--hardware-profile` to verify
  a live full H100 UUID, capacity, MIG state, RAM and evidence disk, then derive
  bounded VMU ratios. Its historical default is not an H100 profile. See
  [the bounded H100 replay procedure](docs/H100_FIRST_REPLAY.md).

The newer bounded shared-functional guards accept `--lock-dir`, but their
small-model/shared-resource contracts do not make them replacements for the
actual-model exclusive timing guard. Other archival helpers intentionally bind
old host/custody locations. No bulk path substitution or old-receipt rewriting
is appropriate. The H100 profile/launcher work below remains an actual next
step, not a gate already closed by importing a clone.

## Evaluation readiness after R9-AH

| Family | Source / functional standing | Remaining gate |
|---|---|---|
| `whitebox_13b_actual`, `whitebox_13b_timing` | Actual pinned 13B, five cuts, native/retained/Djinn complete-output qualification and A40 comparison | Portable H100 resource/launch profile, native reference on that hardware, same-source qualification before timing |
| `response_attribution` | Actual 13B full-output diagnostic; one serializer-copy optimization qualified | Single-pair observation only; not a publication timing campaign |
| `original_roster` | Tiny Llama/Mistral/Phi G50 service switching qualified; P128 qualified on CPU | Actual model assets/inputs, full-size G50 and public P128 qualification |
| `forward_overhead` | Actual GPT-2 P128 public/native observations | Remaining original model cells and H100 measurement profile |
| Capacity | OPT-30B/A40 offloaded execution and comparison tools | Actual Llama-70B oracle/loading path and adequately provisioned L4 host |

The selected actual 13B identity is `meta-llama/Llama-2-13b-hf` at
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`; its requested checkpoint files occupy
26,034,162,834 bytes. Use the existing explicit materializer or transfer a
verified HF cache while preserving its snapshot/blob relationships. A Git clone
does not download these weights. The new host's paths must be recorded in new
preparation receipts; do not edit sealed historical receipts to make them fit.

## Before starting an H100 job

1. Verify the exact published source and installed dependencies in a clean
   checkout, with no import fallback to this development machine.
2. Materialize the selected model/input assets and verify their identities.
3. Prepare a **new** host/device profile and supply explicit host paths and GPU
   UUID to the exclusive launcher. VMU Data/Stack allocation
   scales with device capacity, so the A40 scope is not an H100 launch file.
4. Produce same-hardware native references and qualify each selected arm's
   complete outputs, cleanup and resource use. Old admissions bind old paths,
   source and scopes; they cannot authorize a changed checkout/profile.
5. Only then run the declared warmups/measurements, under exclusive scheduling,
   with complete logs and fresh capture directories. Do not turn this setup
   check into an immediate full-repository test or publication campaign.

This organization task prepares source portability. It does not itself
qualify H100, download another model, revive a historical speedup, or demonstrate
a new C2/C3 application advantage.
