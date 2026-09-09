#!/usr/bin/env bash
# Temporal run: fixed N well below the af=0.2 ceiling (241), vary simulated
# tool-call idle. think_ms sleeps BEFORE each restore (the agent is in its tool
# call); burst_ms is the compute after waking.
set -uo pipefail
B=/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
H=$B/OSDI_Evaluation/expB_session_density
OUT=$H/results_temporal; mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DJINN_MAX_SWAPPED_SESSIONS=100000
cd "$B"
for think in 0 100 500 2000; do
  echo "### think_ms=$think ###"
  python3 -B "$H/session_density_harness.py" \
    --gpu 0 --model llama-2-7b --seq-len 1024 --engine swappool \
    --arms djinn --n-list 160 \
    --active-fraction 0.20 --host-pool-gb 96 --max-rotations 32 \
    --think-ms "$think" --burst-ms 50 \
    --out-dir "$OUT" --tag "think${think}" 2>&1 | grep -E "^\[djinn|MAX SUSTAINED"
done
echo "### temporal complete ###"
