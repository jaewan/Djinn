#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib.sh"

run_and_log() {
  local log_file="$1"
  shift
  mkdir -p "$(dirname "$log_file")"
  log "Running: $*"
  if [[ "${EXP2_TIMEOUT_SECONDS:-0}" != "0" ]]; then
    timeout "${EXP2_TIMEOUT_SECONDS}" "$@" 2>&1 | tee "$log_file"
  else
    "$@" 2>&1 | tee "$log_file"
  fi
}

ROOT="$(repo_root)"
cd "$ROOT"
activate_venv_if_present "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

GPU_ID="${GPU_ID:-0}"
EXP2_MODEL_ID="${EXP2_MODEL_ID:-meta-llama/Llama-2-70b-hf}"
EXP2_RING_BUFFER_GB="${EXP2_RING_BUFFER_GB:-$(choose_ring_buffer_gb "$GPU_ID" "$EXP2_MODEL_ID")}"
EXP2_WARMUP_RUNS="${EXP2_WARMUP_RUNS:-1}"
EXP2_MEASUREMENT_RUNS="${EXP2_MEASUREMENT_RUNS:-2}"
RUN_EXP2_BASELINES="${RUN_EXP2_BASELINES:-0}"
COMPARE_TO_PAPER="${COMPARE_TO_PAPER:-1}"
BASELINE_LATEX="${BASELINE_LATEX:-Paper/Texts/Sec6_Evaluation.tex}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD)}"
RESULTS_DIR="${RESULTS_DIR:-$ROOT/results/a100_pipeline/exp2_a100_$RUN_ID}"
SCRIPTS_DIR="OSDI_Evaluation/exp2_virtual_memory/scripts"

mkdir -p "$RESULTS_DIR"
require_a100_gpu "$GPU_ID"
require_command python3

if ! ulimit -l unlimited >/dev/null 2>&1; then
  log "Could not raise pinned-memory ulimit. Pinned transfer bandwidth may be lower."
fi

log "A100-adapted exp2 configuration"
log "  repo: $ROOT"
log "  model: $EXP2_MODEL_ID"
log "  ring buffer: ${EXP2_RING_BUFFER_GB}GB"
log "  warmup runs: $EXP2_WARMUP_RUNS"
log "  measurement runs: $EXP2_MEASUREMENT_RUNS"

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$RESULTS_DIR/gpu_inventory.csv"

if [[ "$RUN_EXP2_BASELINES" == "1" ]]; then
  if [[ -f "$SCRIPTS_DIR/baseline_gpu_only.py" ]]; then
    run_and_log "$RESULTS_DIR/gpu_only.log" \
      python3 "$SCRIPTS_DIR/baseline_gpu_only.py" \
        --model "$EXP2_MODEL_ID" \
        --output "$RESULTS_DIR/gpu_only.json" \
        --runs "${EXP2_BASELINE_RUNS:-1}" || true
  fi

  if [[ -f "$SCRIPTS_DIR/baseline_hf_accelerate.py" ]]; then
    run_and_log "$RESULTS_DIR/hf_accelerate.log" \
      python3 "$SCRIPTS_DIR/baseline_hf_accelerate.py" \
        --model "$EXP2_MODEL_ID" \
        --output "$RESULTS_DIR/hf_accelerate.json" \
        --warmup-runs "$EXP2_WARMUP_RUNS" \
        --measurement-runs "$EXP2_MEASUREMENT_RUNS"
  fi

  if [[ -f "$SCRIPTS_DIR/baseline_synchronous_offload.py" ]]; then
    run_and_log "$RESULTS_DIR/synchronous_offload.log" \
      python3 "$SCRIPTS_DIR/baseline_synchronous_offload.py" \
        --model "$EXP2_MODEL_ID" \
        --output "$RESULTS_DIR/synchronous_offload.json" || true
  fi
fi

run_and_log "$RESULTS_DIR/djinn_ring_buffer.log" \
  python3 "$SCRIPTS_DIR/djinn_ring_buffer_measurement.py" \
    --model "$EXP2_MODEL_ID" \
    --ring-buffer-gb "$EXP2_RING_BUFFER_GB" \
    --output "$RESULTS_DIR/djinn_ring_buffer.json" \
    --warmup-runs "$EXP2_WARMUP_RUNS" \
    --measurement-runs "$EXP2_MEASUREMENT_RUNS"

python3 - "$RESULTS_DIR/djinn_ring_buffer.json" "$EXP2_RING_BUFFER_GB" <<'PY' 2>&1 | tee "$RESULTS_DIR/functional_validation.log"
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
ring_buffer_gb = float(sys.argv[2])
data = json.loads(path.read_text())
measurements = data.get("measurements", {})
ttft = measurements.get("ttft", {}).get("average_ms")
decode = measurements.get("decode", {}).get("average_ms_per_token")
e2e = measurements.get("e2e", {}).get("average_ms")
model_size = data.get("model_size_gb", 0)

errors = []
for name, value in [("TTFT", ttft), ("decode", decode), ("E2E", e2e)]:
    if not isinstance(value, (int, float)) or value <= 0:
        errors.append(f"{name} is missing or non-positive: {value!r}")

if model_size and model_size <= ring_buffer_gb:
    errors.append(
        f"model_size_gb={model_size:.2f} is not larger than ring_buffer_gb={ring_buffer_gb:.2f}; "
        "this does not exercise fractional residency"
    )

if errors:
    for error in errors:
        print(f"FAIL {error}")
    sys.exit(1)

print(f"PASS TTFT={ttft:.2f}ms decode={decode:.2f}ms/token E2E={e2e:.2f}ms")
print(f"PASS model_size_gb={model_size:.2f} ring_buffer_gb={ring_buffer_gb:.2f}")
PY

if [[ -n "${EXP2_MAX_TTFT_MS:-}" || -n "${EXP2_MAX_DECODE_MS_PER_TOKEN:-}" ]]; then
  python3 - "$RESULTS_DIR/djinn_ring_buffer.json" "${EXP2_MAX_TTFT_MS:-}" "${EXP2_MAX_DECODE_MS_PER_TOKEN:-}" <<'PY' 2>&1 | tee "$RESULTS_DIR/threshold_validation.log"
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text())
max_ttft = float(sys.argv[2]) if sys.argv[2] else None
max_decode = float(sys.argv[3]) if sys.argv[3] else None
ttft = data["measurements"]["ttft"]["average_ms"]
decode = data["measurements"]["decode"]["average_ms_per_token"]
failed = False
if max_ttft is not None and ttft > max_ttft:
    print(f"FAIL TTFT {ttft:.2f}ms exceeds {max_ttft:.2f}ms")
    failed = True
if max_decode is not None and decode > max_decode:
    print(f"FAIL decode {decode:.2f}ms/token exceeds {max_decode:.2f}ms/token")
    failed = True
if failed:
    sys.exit(1)
print("PASS explicit exp2 thresholds")
PY
fi

if [[ "$COMPARE_TO_PAPER" == "1" ]]; then
  PAPER_METRICS_JSON="$RESULTS_DIR/paper_metrics.json"
  python3 "$SCRIPT_DIR/parse_paper_baseline.py" \
    "$BASELINE_LATEX" \
    --hardware A100 \
    --output "$PAPER_METRICS_JSON" \
    2>&1 | tee "$RESULTS_DIR/parse_paper_baseline.log"

  COMPARE_ARGS=(
    --baseline "$PAPER_METRICS_JSON"
    --results "$RESULTS_DIR"
    --mode "${COMPARE_MODE:-no-regression}"
    --tolerance-pct "${TOLERANCE_PCT:-0}"
    --absolute-tolerance "${ABSOLUTE_TOLERANCE:-0}"
    --require exp2.djinn.ttft_ms
    --require exp2.djinn.decode_latency_ms_per_token
    --output "$RESULTS_DIR/comparison.json"
  )

  python3 "$SCRIPT_DIR/compare_paper_metrics.py" "${COMPARE_ARGS[@]}" 2>&1 | tee "$RESULTS_DIR/comparison.log"
fi

log "A100-adapted exp2 verification complete: $RESULTS_DIR"

