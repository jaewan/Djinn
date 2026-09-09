#!/usr/bin/env bash
# A40 duty-cycle sweep. Cap raised via the documented env override so a MEMORY
# bound binds, not the shipped MAX_SWAPPED_SESSIONS constant.
set -uo pipefail
B=/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
H=$B/OSDI_Evaluation/expB_session_density
OUT=$H/results_sweep; mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DJINN_MAX_SWAPPED_SESSIONS=100000
cd "$B"
for af in 0.05 0.10 0.20 0.40; do
  echo "### llama-2-7b seq1024 af=$af (cap raised) ###"
  python3 -B "$H/session_density_harness.py" \
    --gpu 0 --model llama-2-7b --seq-len 1024 --engine swappool \
    --arms djinn,pinned --n-start 24 --n-step 24 --n-max 312 --refine \
    --active-fraction "$af" --host-pool-gb 96 --max-rotations 48 \
    --out-dir "$OUT" --tag "s1024_af${af}" 2>&1 \
    | grep -E "MAX SUSTAINED|rejected|cuda_oom" | tail -4
done
echo "### sweep complete ###"
