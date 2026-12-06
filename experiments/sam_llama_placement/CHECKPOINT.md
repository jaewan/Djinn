# SAM–Llama placement checkpoint

The approved start was `c91ae9ddb2047fcfe69f4926642447ecd6e01562`.
The baseline gate passed on an A40. The CPU suite returned 146 passed and one
skipped. The explicit CUDA gate returned six passed. Fresh isolated SAM
oracles and all seven scored logits matched the prior Djinn, native and
interrupted-upload receipts. The 19.5 GiB Llama witness reproduced its full-logit
digest and held, departed and exclusive ownership checks.

The lifecycle gate reproduced 1,000 retained close records, locks and manager
leases, plus an eight-byte CPU payload admitted under a zero-byte quota.
The bounded worker test then ran 1,000 cycles with at most 60 close records
and no leftover locks or manager leases. Failed seed and CAS charges unwind,
the previous revision remains replayable, and a borrowed backing stays charged
across replacement. The focused CPU suite returned 148 passed and one skipped.

Raw evidence and the baseline manifest are under
`/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/baseline`. The worktree uses the approved Python executable with cached
Hydra, OmegaConf, ANTLR, iopath and portalocker on the SAM import path. The
pinned SAM checkout had no CUDA postprocessing extension, as in the prior run.

From the study worktree, rerun the focused CPU regressions with

```sh
env PYTHONPATH="$PWD" DJINN_IMPORT_MODE=managed CUDA_VISIBLE_DEVICES='' \
  ../.venv-a40-py311/bin/python -B -m pytest -q tests/test_sam2_edit_recovery_workers.py \
  tests/test_gpu_serialization.py tests/test_shared_host_memory.py tests/test_gpu_reservation.py \
  tests/test_owned_phase.py tests/test_completion_safe_launch.py
```

The next gate is common device dispatch and settlement. The commit that
introduces this checkpoint records the verified lifecycle implementation.

## Common dispatch

The focused CPU suite passed with 150 passes and one skip. The separate CUDA
suite passed all six selected tests. The witness recorded zero release with a
live borrower. The mixed dispatch regression cancelled a staged offer twice,
withdrew its original epoch, and observed only the successor publication.
An injected terminal fence failure retained its eight-byte host charge and
refused the following dispatch before either admission or placement sampling.
The lock review traced admission and cleanup to the same task. An admitted
action settles inside that task even when the caller is cancelled. SAM checks
the completion fence before its guarded publication, and Llama uses the
completed-state path to avoid acquiring the device guard a second time.
The Llama adapter's mixed CUDA launch is part of the next gate.

Recheck this gate with the CPU command above or select
`-k 'mixed_dispatch or mixed_owner'`. The next gate is the forced A40 handoff.

## Forced A40 handoff

At 16.5 GiB the resident decode refused before launch. Retiring the predictor
released 300,836,352 allocated bytes and the identical demand then passed.
The decode published KV version two at 513 tokens. The restored original
SAM generation matched isolation on its correction and both track frames,
with exact terminal replay. The interrupted upload, issued-grant protection,
distinct-generation A→B→A and roomy controls passed. The 16.25 GiB run
refused the same decode after release by 16.5 MiB. The 16 GiB run refused
SAM setup. The 16.75, 17 and 19.5 GiB runs admitted the resident decode.

Raw logs and the independently graded qualification are under `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/handoff`.
The next gate is the bounded chooser and its matched comparison with native.

## Timed comparison

The chooser passed the no-notice, late-notice, early-return, headroom, holder
and aging comparisons against the finite trace model. The independent grader
rejects missing offers, duplicate commits and premature physical release and
counts altered or late replies as misses. Both smoke blocks delivered every
reply exactly. The frozen runner source is `29501bf`. Calibration, the
manifest and the matched blocks are under `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/campaign/final`.
The native resident control used an 11 MiB workspace allowance and published
the exact decode at both caps while SAM stayed resident.

All 40 matched process blocks completed. The grader verified all 1,920
replies and recorded 852 exact late replies. The 16.5 GiB arms each
delivered 0/80 joint completions. At 19.5 GiB, Djinn joint delivered 50/80,
Djinn local delivered 56/80, and each native arm delivered 75/80.
The extra CPU regressions passed with 251 passes and four skips. All six
selected CUDA regressions passed.

Run the independent timed grader from the study worktree.

```sh
PYTHONPATH="$PWD" ../.venv-a40-py311/bin/python -B -m experiments.sam_llama_placement.grade \
  --manifest '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/campaign/final/manifest.json' \
  --sam-oracle '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/baseline/baseline-images/oracle.json' \
  --llama-oracle '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/baseline/llama-19.5.json' \
  '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/campaign/final'/block-*.json
```
