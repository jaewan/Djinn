#!/usr/bin/env bash
set -uo pipefail
B=/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
H=$B/OSDI_Evaluation/expB_session_density
OUT=$H/results_gqa; mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DJINN_MAX_SWAPPED_SESSIONS=100000
cd "$B"
for af in 0.10 0.20; do
  echo "### mistral-7b GQA seq2048 af=$af ###"
  python3 -B "$H/session_density_harness.py" \
    --gpu 0 --model mistral-7b --seq-len 2048 --engine swappool \
    --arms djinn,pinned --n-start 40 --n-step 40 --n-max 600 --refine \
    --active-fraction "$af" --host-pool-gb 96 --max-rotations 32 \
    --out-dir "$OUT" --tag "gqa_s2048_af${af}" 2>&1 | grep -E "MAX SUSTAINED"
done
echo "### gqa complete ###"
