#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?new output directory}
mkdir "$out"
export PYTHONPATH="$(git -C "$here" rev-parse --show-toplevel)" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 DJINN_IMPORT_MODE=managed
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TQDM_DISABLE=1 PYTHONHASHSEED=0
unset PYTORCH_ALLOC_CONF CUDA_LAUNCH_BLOCKING
mkdir -p /tmp/djinn-resource-locks
for block in 1 2; do
  caps=(1050 860); patterns=(short_idle resuming long_idle); modes=(fifo_cold edf_cold edf_prepared)
  if [[ $block == 2 ]]; then caps=(860 1050); patterns=(long_idle resuming short_idle); modes=(edf_prepared edf_cold fifo_cold); fi
  for cap in "${caps[@]}"; do
    for pattern in "${patterns[@]}"; do
      trial_modes=("${modes[@]}")
      if [[ $cap == 1050 && $pattern == resuming ]]; then
        if [[ $block == 1 ]]; then trial_modes+=(edf_unflushed); else trial_modes=(edf_unflushed "${modes[@]}"); fi
      fi
      for mode in "${trial_modes[@]}"; do
        name=$pattern-$cap-$block-$mode
        echo "$name"
        flock /tmp/djinn-resource-locks/host-performance.lock flock /tmp/djinn-resource-locks/gpu0.lock \
          python -B "$here/benchmark_service.py" "$out/$name.json" "$pattern" "$cap" "$block" "$mode"
      done
    done
  done
done
