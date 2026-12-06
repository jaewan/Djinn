#!/usr/bin/env bash
set -euo pipefail

folder=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$folder/../.."
mode=${1:?choose study, qualify, or handoff}
shift
case "$mode" in
    study|qualify|handoff|profile_gap) ;;
    *) exit 2 ;;
esac

baseline=$(realpath "${DJINN_BACKING_BASELINE:-../sam_llama_placement_20261205_evidence/baseline}")
export PYTHONPATH="$PWD:$baseline/sam-deps" DJINN_IMPORT_MODE=managed CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TQDM_DISABLE=1
flock /tmp/djinn-resource-locks/host-performance.lock flock /tmp/djinn-resource-locks/gpu0.lock \
    ../.venv-a40-py311/bin/python -B -m "experiments.backing_actions.$mode" \
    --manifest "$folder/frozen.json" \
    --gallery ../Djinn_v4_integrated_data_plane/artifacts/asplos/sam2_assets/videos/bedroom \
    --weights "$HOME/.cache/torch/hub/checkpoints/vgg16-397923af.pth" \
    --corpus experiments/sam_llama_placement/REPORT.md --inputs "$baseline/inputs" \
    --sam-oracle "$baseline/baseline-images/oracle.json" --llama-oracle "$baseline/llama-19.5.json" "$@"
