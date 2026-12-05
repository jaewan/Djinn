#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
profiles=${1:?path to completed matrix}
out=${2:?pass a new directory}
mkdir "$out"
exec 8>/tmp/djinn-resource-locks/host-performance.lock
flock -x 8
exec 9>/tmp/djinn-resource-locks/gpu0.lock
flock -x 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
for cap in 800 1000 1536; do
  for control in reactive djinn; do
    data="$out/$cap-$control.json"
    python -B preflight.py --control "$control" --profile "$profiles/default-resident-calibration.json.gz" \
      --arm delegated --cap-mib "$cap" --placement resident --out "$data" > "$data.log" 2>&1
    gzip -n "$data"
  done
done
