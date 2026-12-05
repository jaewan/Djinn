#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?pass a new output directory}
mkdir "$out"
exec 8>/tmp/djinn-resource-locks/host-performance.lock
flock -x 8
exec 9>/tmp/djinn-resource-locks/gpu0.lock
flock -x 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
for mode in default expandable; do
  if [[ $mode == expandable ]]; then export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; fi
  for placement in resident offloaded; do
    profile="$out/$mode-$placement-calibration.json"
    python -B ../benchmark_reclaim.py --arm keep --cap-mib 1536 --placement "$placement" --out "$profile" > "$profile.log" 2>&1
    gzip -n "$profile"
    for block in 1 2; do
      policies=(reactive native djinn)
      if [[ $block == 2 ]]; then policies=(djinn native reactive); fi
      for control in "${policies[@]}"; do
        data="$out/$mode-$placement-$control-$block.json"
        python -B preflight.py --control "$control" --profile "$profile.gz" --arm delegated --cap-mib 900 --placement "$placement" --out "$data" > "$data.log" 2>&1
        gzip -n "$data"
      done
    done
  done
done
