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
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for placement in resident offloaded; do
  for arm in keep callback delegated serial; do
    stem="$out/$placement-900-$arm"
    python -B allocator_control.py --placement "$placement" --cap-mib 900 --arm "$arm" --out "$stem.json" > "$stem.log" 2>&1
    gzip -n "$stem.json"
  done
done
