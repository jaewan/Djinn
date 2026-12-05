#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?pass a new output directory}
mkdir "$out"
exec 8>/tmp/djinn-resource-locks/host-performance.lock
flock -x 8
exec 9>/tmp/djinn-resource-locks/gpu0.lock
flock -x 9
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=0
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
for mode in default expandable; do
  if [[ $mode == expandable ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  fi
  for placement in resident offloaded; do
    stem="$out/$mode-$placement-900-idle"
    python -B idle_control.py --placement "$placement" --cap-mib 900 --arm keep --out "$stem.json" > "$stem.log" 2>&1
    gzip -n "$stem.json"
  done
done
