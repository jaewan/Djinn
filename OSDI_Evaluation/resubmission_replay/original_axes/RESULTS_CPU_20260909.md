# R9-AA original-axis endpoint readiness — CPU and scheduled tiny-CUDA result

**18/18 common-endpoint cases qualify.** These are current production
`ContinuationExecutor`/`PersistentStateStore` component executions on random
three-layer GPT-2, Llama and OPT models, two seeds, every cut. All compared arms
return complete model logits; actual block, final-normalization, projection and
head visits are recorded. Identity and donor-patched outputs match independently
recomputed full-forward results under the predeclared FP32 criterion. The
independent retained worker passes the same criterion. Repeating identity after
patching recovers the unchanged recipient. Observed close leaves no store
entries, continuation records or retained-worker states.

The initial CPU acquisition qualifies no GPU, public service, original 13B/70B
checkpoint, physical reclamation, performance, application quality or original
numeric claim.
The source snapshot contains broader runtime files for identification; executing
one component does not exercise all included sources.

## Tests and capture

The pinned Python command in `READINESS.md` ran **29 CPU tests**, all passing:
one positive 18-case acquisition/reduction, 21 named evidence mutations, an
actual production-suffix missing-Llama-normalization mutation with intact
independent controls, and six rejected cut-count forms. Mutation discrimination
is for those classes, not proof of reducer or runtime completeness.

Standalone acquisition command:

```bash
CUDA_VISIBLE_DEVICES='' /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python OSDI_Evaluation/resubmission_replay/original_axes/common_endpoint.py --out artifacts/resubmission/20260909_r9aa_original_endpoint_cpu_v1
```

It returned exit 0, `qualified: true`, `cases: 18`, and recorded
`cuda_initialized: false`. A separate `endpoint_reduce.py` invocation verified
the complete file manifest, reloaded all raw tensors, reran the comparisons and
returned exit 0. No saved PASS flags substitute for those comparisons.

Capture: `artifacts/resubmission/20260909_r9aa_original_endpoint_cpu_v1/`.

- Manifest SHA256:
  `68b9e4d149e21011254e461575c4ba2402cf2751c7eca61746cd957d1c544f2b`.
- Executed-source manifest SHA256:
  `028aea6b30943d22b65abc5525647122060489b3355c7279e69927d6c3a0aa5b`.
- Source identity: HEAD `3d4e6b7` plus the copied dirty/untracked executed sources
  and tracked patch; HEAD is not a complete build identity.
- `READINESS.md` was clarified after acquisition to describe the old capacity
  arm's last-position harness output accurately. The capture preserves the
  earlier doc. The executed acquisition/reducer code is unchanged; a standalone
  source-boundary checker and its tests were subsequently added.

## Subsequently scheduled local A40 component gate

Main assigned the idle local GPU after the runtime agent confirmed stable
sources. The existing `resubmission_pilot/run_guarded.py` obtained GPU locks,
verified the empty starting census, monitored process groups throughout, and
reported no foreign process and an empty final census. na1 was not used or
disturbed. This was one tiny FP32 qualification, not a comparative campaign.

```bash
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python OSDI_Evaluation/resubmission_pilot/run_guarded.py --log artifacts/resubmission/20260909_r9aa_original_endpoint_cuda_v1.guard.log --timeout 120 -- /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python OSDI_Evaluation/resubmission_replay/original_axes/common_endpoint.py --device cuda --scheduled-gpu-qualification --out artifacts/resubmission/20260909_r9aa_original_endpoint_cuda_v1
```

**18/18 cases qualify on CUDA** under the same predeclared FP32 criterion and
common-final-logit endpoint. No criterion was relaxed. All raw tensors,
observed stage visits and copied source files are in the sealed CUDA capture.
The guard's 4.267-second launcher episode is administrative duration, not a
model latency or speedup result. The gate deliberately still marks physical
reclamation, public-path and original-checkpoint qualification false; this
acquisition does not measure those obligations.

Before runtime edits resumed, `source_boundary.py` verified **all 221 copied
source entries unchanged** against the live originals. The separate raw check
is `artifacts/resubmission/20260909_r9aa_original_endpoint_cuda_v1.source_boundary.json`.
The checker reads/verifies the sealed capture and does not append to it.
Guard log/status/census are siblings of the capture. Preserve these files with
the directory when performing the main-owned copy-only evidence backup.

The source checker also has five CPU positive/negative tests: stable source,
changed live source, missing live source, corrupt copied source and empty
coverage. It does not prove that no unlisted code executed, only that the
listed source bytes match the acquisition boundary. Result prose and the
additional checker tests were written after the successful boundary check;
the acquisition/reducer and runtime code were not changed by this agent.

Final CPU suite: **34 passed** (the prior 29 plus those five source tests).
Separate CUDA-capture reduction verified the seal and reloaded the raw tensors,
returning exit 0. The CUDA capture manifest SHA256 is
`c8c9f9c6ba0e6ff22b5adb5324409007d7afe5fbee383470e2add3986134ec6a`;
the source-boundary check SHA256 is
`84d38e76eac1d20797920ef48c4adea4a8c282932a706d2a27f97a53cf0a2e2a`.
Four guard census observations reported no foreign process.

## What this advances

The old white-box evaluation mixed different result endpoints and inconsistent
depth conventions. The small current gate now explicitly validates the corrected
common-final-result endpoint, including the final-layer cut and a real
normalization failure discriminator. It is an executable readiness ingredient,
not a replacement for the already stronger R9 public GPT-2/OPT qualification or
an original-model replay. It reuses those independent implementations rather
than introducing another copied suffix loop.

Next at this packet's initial handoff: main integrates the bounded turnover work;
that public gate has since completed under master §14.42. Qualify the retained original
models and portable service commands; add the small explicit-128-token native/
public forward acquisition. The 200-request switching policy, actual 13B
white-box depth sweep, actual 70B capacity cell and overhead/cache campaign
remain distinct work. Existing C2/C3 negative findings are unchanged, and a new
C2/C3 winner is not a prerequisite under master §14.41.
