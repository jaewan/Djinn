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
  if [[ "${COMMAND_TIMEOUT_SECONDS:-0}" != "0" ]]; then
    timeout "${COMMAND_TIMEOUT_SECONDS}" "$@" 2>&1 | tee "$log_file"
  else
    "$@" 2>&1 | tee "$log_file"
  fi
}

ROOT="$(repo_root)"
cd "$ROOT"
activate_venv_if_present "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

GPU_ID="${GPU_ID:-0}"
DJINN_SERVER_HOST="${DJINN_SERVER_HOST:-127.0.0.1}"
DJINN_SERVER_PORT="${DJINN_SERVER_PORT:-5556}"
BASELINE_LATEX="${BASELINE_LATEX:-Paper/Texts/Sec6_Evaluation.tex}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD)}"
RESULTS_DIR="${RESULTS_DIR:-$ROOT/results/a100_pipeline/current_$RUN_ID}"
PAPER_METRICS_JSON="$RESULTS_DIR/paper_metrics.json"
COMPARE_MODE="${COMPARE_MODE:-no-regression}"
TOLERANCE_PCT="${TOLERANCE_PCT:-0}"
ABSOLUTE_TOLERANCE="${ABSOLUTE_TOLERANCE:-0}"

RUN_EXP1="${RUN_EXP1:-1}"
RUN_EXP2="${RUN_EXP2:-0}"
RUN_EXP3="${RUN_EXP3:-1}"
RUN_ABLATION="${RUN_ABLATION:-0}"

EXP1_N_AGENTS="${EXP1_N_AGENTS:-200}"
EXP1_BUFFER_GB="${EXP1_BUFFER_GB:-25.0}"
EXP1_CONFIG="${EXP1_CONFIG:-OSDI_Evaluation/exp1_semantic_scheduler/configs/multimodel_7b.yaml}"
EXP1_TRACE="$RESULTS_DIR/exp1/multimodel_7b_n${EXP1_N_AGENTS}.json"

EXP3_MODEL="${EXP3_MODEL:-meta-llama/Llama-2-13b-hf}"
EXP3_LAYERS=(${EXP3_LAYERS:-1 10 20 30 39})
EXP3_MAX_LENGTH="${EXP3_MAX_LENGTH:-2048}"
EXP3_WARMUP="${EXP3_WARMUP:-2}"
EXP3_REPEAT="${EXP3_REPEAT:-5}"

mkdir -p "$RESULTS_DIR"
require_a100_gpu "$GPU_ID"
require_command python3

if ! ulimit -l unlimited >/dev/null 2>&1; then
  log "Could not raise pinned-memory ulimit. H2D/D2H bandwidth may be lower."
fi

trap stop_djinn_server_if_started EXIT

log "Writing hardware inventory"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$RESULTS_DIR/gpu_inventory.csv"

log "Parsing paper baseline metrics from $BASELINE_LATEX"
python3 "$SCRIPT_DIR/parse_paper_baseline.py" \
  "$BASELINE_LATEX" \
  --hardware A100 \
  --output "$PAPER_METRICS_JSON" \
  2>&1 | tee "$RESULTS_DIR/parse_paper_baseline.log"

if [[ "$RUN_EXP1" == "1" ]]; then
  log "Step 1: running current-branch multi-model A100 baseline (exp1-compatible)"
  mkdir -p "$(dirname "$EXP1_TRACE")"
  run_and_log "$RESULTS_DIR/exp1/generate_trace.log" \
    python3 OSDI_Evaluation/exp1_semantic_scheduler/scripts/generate_multimodel_trace_7b.py \
      --config "$EXP1_CONFIG" \
      --n-agents "$EXP1_N_AGENTS" \
      --output "$EXP1_TRACE" \
      --seed "${EXP1_SEED:-42}"

  run_and_log "$RESULTS_DIR/exp1/djinn_7b_real.log" \
    python3 OSDI_Evaluation/exp1_semantic_scheduler/scripts/run_multimodel_7b.py \
      --trace-file "$EXP1_TRACE" \
      --config-file "$EXP1_CONFIG" \
      --buffer-gb "$EXP1_BUFFER_GB" \
      --output-file "$RESULTS_DIR/exp1/djinn_7b_real.json"
fi

if [[ "$RUN_EXP2" == "1" ]]; then
  log "Running A100-adapted memory-virtualization test"
  COMPARE_TO_PAPER=0 RESULTS_DIR="$RESULTS_DIR/exp2" REPO_DIR="$ROOT" \
    "$SCRIPT_DIR/run_exp2_a100_adapted.sh"
fi

if [[ "$RUN_EXP3" == "1" || "$RUN_ABLATION" == "1" ]]; then
  SERVER_RING_BUFFER_GB="${SERVER_RING_BUFFER_GB:-$(choose_ring_buffer_gb "$GPU_ID" "$EXP3_MODEL")}"
  start_djinn_server_if_needed \
    "$ROOT" \
    "$DJINN_SERVER_HOST" \
    "$DJINN_SERVER_PORT" \
    "$GPU_ID" \
    "$RESULTS_DIR/djinn_server.log" \
    "$SERVER_RING_BUFFER_GB"
fi

if [[ "$RUN_EXP3" == "1" ]]; then
  log "Running white-box resume latency baseline on A100"
  run_and_log "$RESULTS_DIR/exp3_resume/run_experiment3_resume_latency.log" \
    python3 OSDI_Evaluation/exp3_whitebox_debugging/scripts/run_experiment3_resume_latency.py \
      --model "$EXP3_MODEL" \
      --layers "${EXP3_LAYERS[@]}" \
      --max-length "$EXP3_MAX_LENGTH" \
      --server "$DJINN_SERVER_HOST:$DJINN_SERVER_PORT" \
      --warmup "$EXP3_WARMUP" \
      --repeat "$EXP3_REPEAT" \
      --output-dir "$RESULTS_DIR/exp3_resume"
fi

if [[ "$RUN_ABLATION" == "1" ]]; then
  log "Running A100 ablations"
  (
    cd OSDI_Evaluation/ablation/scripts
    run_and_log "$RESULTS_DIR/ablation/run_ablations.log" \
      python3 run_ablations.py \
        --server "$DJINN_SERVER_HOST:$DJINN_SERVER_PORT" \
        --output "$RESULTS_DIR/ablation" \
        --model-sweep
  )
fi

COMPARE_REQUIRES=()
if [[ "$RUN_EXP1" == "1" ]]; then
  COMPARE_REQUIRES+=(--require exp1.djinn.p50_total_latency_ms)
  COMPARE_REQUIRES+=(--require exp1.djinn.p99_total_latency_ms)
  COMPARE_REQUIRES+=(--require exp1.djinn.reliability_percent)
fi
if [[ "$RUN_EXP2" == "1" ]]; then
  COMPARE_REQUIRES+=(--require exp2.djinn.ttft_ms)
  COMPARE_REQUIRES+=(--require exp2.djinn.decode_latency_ms_per_token)
fi
if [[ "$RUN_EXP3" == "1" ]]; then
  COMPARE_REQUIRES+=(--require exp3.djinn.resume_latency_max_ms)
  COMPARE_REQUIRES+=(--require exp3.djinn.layer30_resume_latency_ms)
fi
if [[ "$RUN_ABLATION" == "1" ]]; then
  COMPARE_REQUIRES+=(--require ablation.plan_cache.hit_rate_percent)
fi

if (( ${#COMPARE_REQUIRES[@]} > 0 )); then
  log "Comparing live A100 results against parsed paper metrics"
  python3 "$SCRIPT_DIR/compare_paper_metrics.py" \
    --baseline "$PAPER_METRICS_JSON" \
    --results "$RESULTS_DIR" \
    --mode "$COMPARE_MODE" \
    --tolerance-pct "$TOLERANCE_PCT" \
    --absolute-tolerance "$ABSOLUTE_TOLERANCE" \
    "${COMPARE_REQUIRES[@]}" \
    --output "$RESULTS_DIR/comparison.json" \
    2>&1 | tee "$RESULTS_DIR/comparison.log"
fi

log "Current-branch A100 baseline complete: $RESULTS_DIR"

