#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
out=${1:?new output directory}
mkdir "$out"
export PYTHONPATH="$repo" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DJINN_IMPORT_MODE=managed TQDM_DISABLE=1 PYTHONHASHSEED=0
unset CUDA_LAUNCH_BLOCKING PYTORCH_ALLOC_CONF
mkdir -p /tmp/djinn-resource-locks
for repeat in 1 2; do
    blocks=(1 2)
    arms=(native djinn)
    policies=(fifo edf)
    if [[ $repeat == 2 ]]; then blocks=(2 1); arms=(djinn native); policies=(edf fifo); fi
    for block in "${blocks[@]}"; do
        for arm in "${arms[@]}"; do
            for policy in "${policies[@]}"; do
                flock /tmp/djinn-resource-locks/host-performance.lock flock /tmp/djinn-resource-locks/gpu0.lock \
                    python -B "$here/validate.py" "$out/$arm-$block-$policy-$repeat.json" "$arm" "$block" "$policy"
            done
        done
    done
done
