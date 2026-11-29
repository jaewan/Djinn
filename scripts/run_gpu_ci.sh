#!/usr/bin/env bash
# Explicit CUDA source gates plus bounded sanitizer coverage. Sanitizer tools
# complement value/lifetime tests; racecheck/synccheck do not prove Python
# ownership ordering or all global-memory/stream races.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_prog="${DJINN_CI_PYTHON:-python}"
sanitizer_prog="${COMPUTE_SANITIZER:-compute-sanitizer}"
if [[ -z "${COMPUTE_SANITIZER:-}" ]] && ! command -v "$sanitizer_prog" >/dev/null 2>&1; then
  if [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer" ]]; then
    sanitizer_prog="${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer"
  fi
fi
if ! command -v "$sanitizer_prog" >/dev/null 2>&1; then
  echo "CUDA qualification requires compute-sanitizer: $sanitizer_prog" >&2
  exit 2
fi
"$python_prog" -c 'import torch; assert torch.cuda.is_available(), "CUDA qualification requires a real CUDA device"; assert torch.__version__ == "2.8.0+cu128", torch.__version__; print(torch.__version__, torch.cuda.get_device_name(0))'
export DJINN_TEST_PUBLIC_PROFILE_GPU=1
export DJINN_TEST_COHORT_DEVICE=cuda
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
report_dir="${DJINN_CI_REPORT_DIR:-${RUNNER_TEMP:-/tmp}/djinn-gpu-ci-$$}"
mkdir -p "$report_dir"
"$python_prog" -B scripts/run_qualification.py gpu --junitxml "$report_dir/gpu.xml"
"$python_prog" -B scripts/run_qualification.py gpu-legacy-fixtures --junitxml "$report_dir/gpu-legacy-fixtures.xml"
# Native CUDA sleep instrumentation can retain Python frames across test files
# under memcheck. Keep ordinary execution combined; instrument each unchanged
# file separately. This does not qualify combined-process sanitizer lifetimes.
"$python_prog" -B scripts/run_qualification.py gpu --sanitizer memcheck --isolate-sanitizer-files --compute-sanitizer "$sanitizer_prog" --junitxml "$report_dir/memcheck.xml"
for sanitizer_tool in racecheck synccheck; do
  "$python_prog" -B scripts/run_qualification.py gpu-concurrency --sanitizer "$sanitizer_tool" --isolate-sanitizer-files --compute-sanitizer "$sanitizer_prog" --junitxml "$report_dir/$sanitizer_tool.xml"
done
