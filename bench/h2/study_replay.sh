#!/usr/bin/env bash
set -euo pipefail
tools=$(cd "$(dirname "$0")" && pwd)
bench=$(dirname "$tools")
runtime=$(dirname "$bench")
study=$(realpath -m "${H2_EVIDENCE:-$PWD/runs_h2}")
archive=$(realpath -m "${H2_ARCHIVE:-$study}")
python=${PYTHON:-python3}
export H2_EVIDENCE="$study" H2_ARCHIVE="$archive"
export PYTHONPATH="$bench:$runtime"
mode=$1
tenants=$2
seed=$3
duration=$4
label=${5:-main}
test "${NSWEEP_LOCKED:-}" = 1
run="$study/runs/$mode-n$tenants-s$seed-d$duration-$label"
mkdir -p "$study/runs" "$study/diagnostics"
mkdir "$run"
"$python" -B "$tools/environment.py" > "$run/host-before.json"
date -u -Is > "$run/started.txt"
if [[ -n "${H2_TRACE_OVERRIDE:-}" ]]; then
    H2_TRACE_OVERRIDE=$(realpath "$H2_TRACE_OVERRIDE")
fi
cd "$bench"
entry=(-m runners.h2_followup)
if [[ "$label" = fixed ]]; then entry+=(--fixed); fi
set +e
"$python" -B "$tools/attest_gpu.py" "$run/gpu-owners.jsonl" \
    "$python" -B "${entry[@]}" --mode "$mode" \
    --source "$runtime" --trace "${H2_TRACE_OVERRIDE:-$archive/traces/n${tenants}_s${seed}.jsonl}" \
    --duration "$duration" --out "$run/results.jsonl" > "$run/runner.log" 2>&1
status=$?
set -e
date -u -Is > "$run/ended.txt"
"$python" -B "$tools/environment.py" > "$run/host-after.json"
if [[ "$status" = 75 ]]; then
    quarantine=$(mktemp -d "$study/diagnostics/$mode-n$tenants-s$seed-d$duration-$label-gpu-overlap.XXXXXX")
    mv "$run" "$quarantine/run"
    printf '%s\n' "$status" > "$quarantine/run/exit"
    exit 3
fi
printf '%s\n' "$status" > "$run/exit"
exit "$status"
