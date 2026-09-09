# H100 environment for the selected replay

Keep the qualified software stack, not the cloud image's default Python stack:

| Component | Selected configuration |
|---|---|
| Platform | Linux x86-64; one full H100, normally 80 GB for the selected H100 cells |
| Python | 3.11 |
| PyTorch / torchvision | `2.8.0+cu128` / `0.23.0+cu128` |
| CUDA runtime | 12.8, supplied by the PyTorch wheel dependencies |
| NVIDIA driver | Current supported datacenter release, at least `570.124.06` recommended |
| Transformers | `4.44.2`, not a silent upgrade to a newer model API |
| Selected model execution | FP16 weights, eager attention, the frozen per-experiment output/cache contract |

The official [PyTorch 2.8 installation matrix](https://pytorch.org/get-started/previous-versions/)
provides the `cu128` wheels. Use the installation commands and observed direct
dependency pins in [REPRODUCING.md](../REPRODUCING.md). This is not a transitive
wheel lock or a fresh-install qualification. Keep specialist baseline
environments separate; matching a driver does not make their dependencies
interchangeable.

## Driver version is not the installed CUDA toolkit

NVIDIA lists Linux driver `570.124.06` for CUDA 12.8 Update 1 and supports newer
drivers running older CUDA applications. This is the conservative new-host
recommendation, **not** an assertion that every older driver must fail.
[CUDA 12.8 Update 1 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html).

CUDA 12.x also has a Linux minor-version compatibility floor of `525.60.13`,
with limitations for newer driver features and PTX/JIT compilation. It is not
a blanket guarantee for arbitrary libraries or compiled kernels.
[NVIDIA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
The local A40's driver is `560.35.03`, and the recorded selected eager runs used
`torch 2.8.0+cu128`; that is an observation, not H100 qualification or a reason
to provision an older cloud driver.

The CUDA version shown by `nvidia-smi` describes the driver's CUDA capability;
`torch.version.cuda` identifies the PyTorch build. They need not be identical.
A newer driver displaying CUDA 13 is not a request to replace the `cu128`
wheels. A system-wide CUDA toolkit/`nvcc` is not needed for the selected eager
PyTorch replay path; custom extension builds or other baseline stacks may add
their own compiler/toolkit requirements.

The existing wheel reports compiled architectures including `sm_90` (H100).
This was read without initializing CUDA. It establishes compiled architecture
support, not actual H100 numerical, memory or performance qualification.

## Limits that still matter

The checkout location can differ from this machine's. Setup paths are relative;
machine assets and launch profiles must be resolved anew on H100. See
[path portability](../REPRODUCING.md#paths-on-a-different-machine) for confirmed
hardcoded dependencies in older launch/preparation helpers. A passing CPU
clone/import check is not proof that those GPU launchers are portable.

- Do not interpret a working A40 profile as an H100 profile. Re-derive VMU,
  ring, host-memory, lock-directory and asset-path settings on the new host.
- Use one exclusive GPU for publication timing. A MIG slice, shared GPU,
  different H100 memory size, or PCIe versus SXM is a different resource profile
  and must be recorded; do not silently pool their results.
- GPU support does not remove CPU-RAM, checkpoint-storage or loading-copy limits.
  The 70B/L4 family is a separate adequately provisioned host experiment, not an
  automatic consequence of obtaining an H100.
- Current selected replay is single-GPU. This package does not qualify tensor
  parallelism, distributed execution, `torch.compile`, or CUDA graphs.
- Freeze the exact installed versions and hardware profile per campaign. There
  is no established Djinn-specific CUDA upper limit; untested stack changes still
  require qualification rather than inheriting an old PASS.

CPU-only checks after installing in a clean clone:

```bash
python -B scripts/replay_source_packet.py smoke-checkout
python -c 'import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__)'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

Then produce same-hardware independent references and short correctness/resource
qualifications before measuring. These commands do not run that GPU gate.
