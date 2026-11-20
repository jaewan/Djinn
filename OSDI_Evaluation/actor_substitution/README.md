# Actor substitution: bounded CPU study

The [reviewed plan](../../docs/DJINN_ACTOR_SUBSTITUTION_EXECUTION_PLAN_20260929.md)
asks whether an independent actor supplies the same selected live-alias,
mutation, movement and completion contract. It is a mechanism comparison,
not an application, GPU performance or novelty experiment. Production Djinn
is frozen; all new code is evaluation code.

Frozen inputs and results are in `artifacts/actor_substitution_20260929/`.
Both arms use separate CPU worker processes, GPU-free drivers and their actual
transports. CPU parking means distinct CPU storage plus placement state; it
does not establish CUDA ordering or GPU memory savings. Instrumented execution
is for correctness, not a fair clean timing comparison.

From the repository root, the qualified environment is
`/tmp/djinn-integrated-review-venv/bin/python` (Python 3.13, Torch 2.8).
Use `CUDA_VISIBLE_DEVICES=''`, `PYTHONPATH=$PWD`, `OMP_NUM_THREADS=1`,
and `MKL_NUM_THREADS=1`. The managed launcher also passes `--gpu -1`
to the production supervisor so its child cannot re-enable CUDA visibility.

Run one arm into a fresh directory:

```sh
python -m OSDI_Evaluation.actor_substitution.runner_cpu \
  --contract artifacts/actor_substitution_20260929/CONTRACT.json \
  --arm actor --output /tmp/actor-new-run --negative-controls
```

Substitute `--arm djinn` for the managed route. The command prints an external
run commitment path/hash. Retain that commitment alongside the source archive,
raw results, actual process import evidence and worker logs. Failures are kept.
The native oracle was frozen independently before acquisition. The offline
validator imports neither PyTorch nor either runtime:

```sh
python -m OSDI_Evaluation.actor_substitution.validate \
  --contract artifacts/actor_substitution_20260929/CONTRACT.json \
  --run /tmp/actor-new-run --commitment PATH_PRINTED_BY_ACQUISITION
```

H4 requires a complete both-arm source freeze created before first execution.
Pass `--histories H1,H2,H3a,H3b_delivered,H3b_abandoned,H4` and
`--source-freeze PATH`. Never overwrite a first-exposure result or silently
update a frozen protocol. The reducer requires both full runs, their independently
retained commitments, both negative controls and identical source:

```sh
python -m OSDI_Evaluation.actor_substitution.reduce \
  --contract artifacts/actor_substitution_20260929/CONTRACT.json \
  --actor ACTOR_RUN --actor-commitment ACTOR_COMMITMENT \
  --djinn DJINN_RUN --djinn-commitment DJINN_COMMITMENT
```

Success means `CPU_SUBSTITUTE_COST_UNRESOLVED`. A later physical gate needs
its own numeric reviewed protocol and explicit selection under Stage C.

## A40 follow-up

The [physical follow-up report](../../artifacts/actor_physical_20260929/REVIEW.md)
records the amended GPU comparison and all failed/interrupted attempts. Clean
endpoint timings and diagnostic accounting are separate. gpu_lifecycle.py runs
complete scaled H1 episodes with independent GPU-free drivers; gpu_controls.py
qualifies native pending-write completion. gpu_campaign.py freezes ordering and
checks device/worker resource caps. GPU adapters explicitly use the existing
lazy Text/0.25 GiB tensor-only policy; production defaults are unchanged.

The final result is ENDPOINT_SCREEN_REPORTED_TOTAL_COST_UNRESOLVED, not a passing
whole-cost substitution gate. Do not rerun acquisition blindly: the recorded
protocol has an original two-hour deadline, explicit amendments, and frozen source
identities. Use the report and protocol to review any future acquisition decision.

## Causal engineering follow-up

The separately authorized [engineering packet](../../artifacts/actor_engineering_20260929/PLAN.md)
keeps the original results intact. `DJINN_ACTOR_SINGLE_WRITE_EAGER=1` selects
ordinary eager frontend dispatch for a single private write in the evaluation
adapter; multi-write transactions remain grouped. This is an opt-in evaluation
variant, not a changed production default. Its admission to timing requires the
same CPU and actual-pending-write GPU controls.

`gpu_lifecycle --reuse-owners` is a separately labeled recurring-work contract,
not H1. Setup is outside recurring timing; final owner closure, survivor check,
and storage drain remain inside complete-run timing. Default behavior remains
full H1. `DJINN_ACTOR_OPERATION_PROFILE_DIR` enables outer adapter timing; existing
`DJINN_REMOTE_TENSOR_PROFILE_DIR` plus `DJINN_REMOTE_TENSOR_PROFILE_TAG` enables
nested production spans. Profiling runs must never be reported as clean timings.
Profile flush status is captured; evidence JSON persistence is outside the primary
complete-run timer, while mandatory final inventory drain remains inside it.

New runtime engineering qualifications can set `DJINN_ACTOR_SOURCE_QUALIFICATION`
to an explicit JSON file with schema `djinn.actor_source_qualification/v1`,
`parent` equal to the complete historical production manifest, and `overrides`
containing only declared replacement hashes for existing members. Every file is
still hash-checked. Without this setting the historical source guard is unchanged.
Do not regenerate the old manifest to make a changed implementation pass. See
`artifacts/payload_receive_20260929/*_qualification.json` and its frozen source
archives for the first single-runtime-file comparison using this mechanism.
