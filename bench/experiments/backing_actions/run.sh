#!/usr/bin/env bash
set -euo pipefail

folder=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bench=$(dirname "$(dirname "$folder")")
baseline=$(realpath "${DJINN_BACKING_BASELINE:?set the SAM and Llama baseline evidence directory}")
manifest=$(realpath "${DJINN_BACKING_MANIFEST:?set the frozen backing-action manifest}")
corpus=$(realpath "${DJINN_BACKING_CORPUS:?set the text corpus named by the manifest}")
gallery=$(realpath "${DJINN_BACKING_GALLERY:-${DJINN_SAM2_ASSETS:-$HOME/.cache/djinn/sam2_assets}/videos/bedroom}")
weights=$(realpath "${DJINN_VGG_WEIGHTS:-$HOME/.cache/torch/hub/checkpoints/vgg16-397923af.pth}")
mode=${1:?choose study, qualify, handoff, or profile_gap}
shift
case "$mode" in
    study|qualify|handoff|profile_gap) ;;
    *) exit 2 ;;
esac
export PYTHONPATH="$bench:$(dirname "$bench"):$baseline/sam-deps" DJINN_IMPORT_MODE=managed CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TQDM_DISABLE=1
locks=/tmp/djinn-resource-locks
mkdir -p "$locks"
exec flock "$locks/host-performance.lock" flock "$locks/gpu0.lock" \
    "${PYTHON:-python3}" -B -m "experiments.backing_actions.$mode" \
    --manifest "$manifest" --gallery "$gallery" --weights "$weights" --corpus "$corpus" --inputs "$baseline/inputs" \
    --sam-oracle "$baseline/baseline-images/oracle.json" --llama-oracle "$baseline/llama-19.5.json" "$@"
