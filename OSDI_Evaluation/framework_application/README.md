# Framework application decision study

Read CONTRACT.md before running; results and limitations are in
`artifacts/framework_application_20260921/REVIEW.md`. This is projection analysis
on captured GPT-2 activations, not remote transformer execution.

Run from the repository root with the A40 environment. Use a fresh output root
for a new acquisition; do not overwrite the recorded evidence.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
PYTHON=/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python
$PYTHON -m OSDI_Evaluation.framework_application.capture_fixture --out /tmp/djinn_application_new/capture
$PYTHON -m OSDI_Evaluation.framework_application.native_slice --fixture /tmp/djinn_application_new/capture/fixture.pt --output /tmp/djinn_application_new/native_v1/result.json --repeats 12 --warmup 2
$PYTHON -m OSDI_Evaluation.framework_application.remote_slice --fixture /tmp/djinn_application_new/capture/fixture.pt --output /tmp/djinn_application_new/djinn_v1 --iterations 12 --warmup 2 --timeout 45
```

Repeat in reversed arm order into v2 directories. The existing summarize module
reduces the recorded artifact root, not arbitrary acquisition directories.
For separate diagnostic attribution, add --profile and use a separate output
directory; do not mix these timings into unprofiled comparisons.

Focused CPU fault/ownership validation:

```bash
CUDA_VISIBLE_DEVICES='' $PYTHON -m pytest -q tests/test_remote_tensor_groups.py tests/test_remote_tensor_retirement.py tests/test_remote_tensor_residency.py tests/test_remote_tensor_shared_capability.py tests/test_remote_tensor_outcomes.py OSDI_Evaluation/framework_application/test_restore_cancellation.py
```

The restore cancellation test uses a CPU fixture and internal sequence adjustment;
it does not qualify GPU DMA cancellation or public ambiguous-response recovery.
