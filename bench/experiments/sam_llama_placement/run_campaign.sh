#!/usr/bin/env bash
set -euo pipefail

baseline=$(realpath "${1:?baseline evidence directory}")
handoff=$(realpath "${2:?handoff evidence directory}")
out=${3:?new campaign evidence directory}
mkdir "$out"
out=$(realpath "$out")
root=$(git rev-parse --show-toplevel)
cd "$root/bench"
python=${PYTHON:-python3}
export PYTHONPATH="$root/bench:$root:$baseline/sam-deps" DJINN_IMPORT_MODE=managed CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTORCH_ALLOC_CONF CUDA_LAUNCH_BLOCKING

mkdir -p /tmp/djinn-resource-locks
sam_oracle="$baseline/baseline-images/oracle.json"
llama_oracle="$baseline/llama-19.5.json"
run() {
    flock /tmp/djinn-resource-locks/host-performance.lock flock /tmp/djinn-resource-locks/gpu0.lock \
        "$python" -B -m experiments.sam_llama_placement.campaign \
        --inputs "$baseline/inputs" --sam-oracle "$sam_oracle" --llama-oracle "$llama_oracle" "$@"
}

run --cap 19.5 --calibrate 20 --output "$out/calibration.json" >"$out/calibration.log" 2>&1
"$python" -B -m experiments.sam_llama_placement.freeze --calibration "$out/calibration.json" \
    --handoff "$handoff/verified-16.5-bracket.json" --roomy "$handoff/verified-19.5-roomy.json" \
    --baseline "$baseline/manifest.json" --output "$out/manifest.json"

for cap in 16.5 19.5; do
    run --cap "$cap" --resident --manifest "$out/manifest.json" --output "$out/resident-$cap.json" \
        >"$out/resident-$cap.log" 2>&1
done

for block in $(seq 0 19); do
    caps=(16.5 19.5)
    if (( block % 2 )); then caps=(19.5 16.5); fi
    for cap in "${caps[@]}"; do
        name=block-$block-$cap
        run --cap "$cap" --block "$block" --manifest "$out/manifest.json" --output "$out/$name.json" \
            >"$out/$name.log" 2>&1
        printf '%s\n' "$name"
    done
done

"$python" -B -m experiments.sam_llama_placement.grade --manifest "$out/manifest.json" \
    --sam-oracle "$sam_oracle" --llama-oracle "$llama_oracle" "$out"/block-*.json >"$out/summary.json"
