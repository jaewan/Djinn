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
