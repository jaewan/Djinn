#!/usr/bin/env bash
# Exp B - session-density density-curve + memory-ledger driver (single A40, 46 GB).
#
# Produces the honest replacement for the fabricated "80 vs 48" number:
# a MEASURED density curve (max N per arm) + full GPU/host memory ledger.
#
# Everything is measured on the real HostSwapPool / KVSessionManager; nothing
# is hardcoded. Edit MODEL / SEQ / arms below to taste.
set -euo pipefail

GPU="${GPU:-0}"
MODEL="${MODEL:-llama-2-7b}"       # try mistral-7b (GQA) or tinyllama-1.1b for quick runs
SEQ="${SEQ:-2048}"
HOST_POOL_GB="${HOST_POOL_GB:-32}" # keep <= host RAM headroom
ACTIVE_FRAC="${ACTIVE_FRAC:-0.2}"  # interactive: ~20% of sessions active at once
ENGINE="${ENGINE:-swappool}"       # swappool (default) | kvmgr (full async stack)
ARMS="${ARMS:-djinn,pinned,process}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HERE/results}"

# Reduce fragmentation-driven false OOM so the boundary reflects real capacity.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$OUT"

python "$HERE/session_density_harness.py" \
  --gpu "$GPU" --model "$MODEL" --seq-len "$SEQ" \
  --engine "$ENGINE" --arms "$ARMS" \
  --n-start 4 --n-step 4 --n-max 512 --refine \
  --active-fraction "$ACTIVE_FRAC" --host-pool-gb "$HOST_POOL_GB" \
  --max-rotations 64 \
  --out-dir "$OUT" --tag "seq${SEQ}"

# Plot the newest result.
LATEST="$(ls -t "$OUT"/expB_*.json | head -1)"
python "$HERE/plot_density.py" "$LATEST" || true
echo "Done. Results in $OUT"
