# R2 residency protocol v2.1: study-environment amendment

Status: **prospectively frozen before any v2 workload outcome**

Date: 2026-08-19

This amendment changes no frame, input, phase, threshold, reducer, or stop rule in
v2. It closes the runtime-compatibility ambiguity before execution.

The whole-frame study environment is the already isolated
`.venv-a40-ndif-src-20260818`: Python 3.13, PyTorch 2.8.0+cu128, torchvision
0.23.0+cu128, transformers 5.15.0, and diffusers 0.39.0. Its complete package set
is sealed in result provenance. DETR may use only the pre-existing isolated
`timm==1.0.20` target recorded by v1.

Transformers 5.15.0 is outside Djinn's application dependency declaration
`>=4.40.0,<4.45`. Therefore:

- v2 measures public workload structure only and provides **no** Djinn
  compatibility evidence;
- no v2 result may be described as executing through Djinn;
- every row records the study runtime identity;
- an API/version failure is recorded as unavailable and may not be repaired or
  replaced after outcomes are read; and
- any later Djinn comparison requires its own matched, declared environment.

The dependency mismatch cannot make a positive population result evidence for
Djinn. It can only limit external validity or increase unavailability under the
already frozen reducer.
