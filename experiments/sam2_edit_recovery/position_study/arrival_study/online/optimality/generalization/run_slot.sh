#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$(git -C "$here" rev-parse --show-toplevel)" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export DJINN_IMPORT_MODE=managed TQDM_DISABLE=1 PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTORCH_ALLOC_CONF CUDA_LAUNCH_BLOCKING
assets=$(realpath "${1:?qualified distinct checkpoint directory}")
out=${2:?new output directory}
mkdir -p /tmp/djinn-resource-locks
mkdir "$out"
for block in 1 2; do
    caps=(860 1050)
    patterns=(resuming short_idle long_idle)
    arms=(djinn native)
    if [[ $block == 2 ]]; then caps=(1050 860); patterns=(long_idle short_idle resuming); arms=(native djinn); fi
    for cap in "${caps[@]}"; do
        for pattern in "${patterns[@]}"; do
            for arm in "${arms[@]}"; do
                mode=edf_cold
                if [[ $cap == 1050 ]]; then mode=edf_prepared; fi
                modes=(single_slot "$mode")
                if [[ $block == 2 ]]; then modes=("$mode" single_slot); fi
                if [[ $cap == 860 && $pattern == resuming ]]; then modes+=(single_slot_cold); fi
                for option in "${modes[@]}"; do
                    name=$arm-$pattern-$cap-$block-$option
                    echo "$name"
                    flock /tmp/djinn-resource-locks/host-performance.lock flock /tmp/djinn-resource-locks/gpu0.lock \
                        python -B "$here/../service/benchmark_service.py" "$out/$name.json" "$pattern" "$cap" "$block" "$option" \
                                  --distinct-assets "$assets" --arm "$arm"
                done
            done
        done
    done
done
