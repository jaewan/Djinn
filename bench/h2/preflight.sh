#!/usr/bin/env bash
set -u
tools=$(cd "$(dirname "$0")" && pwd)
bench=$(dirname "$tools")
runtime=$(dirname "$bench")
study=$(realpath -m "${H2_EVIDENCE:-$PWD/runs_h2}")
archive=$(realpath -m "${H2_ARCHIVE:-$study}")
python=${PYTHON:-python3}
export H2_EVIDENCE="$study" H2_ARCHIVE="$archive"
export PYTHONPATH="$bench:$runtime"
test "${NSWEEP_LOCKED:-}" = 1 || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DJINN_IMPORT_MODE=managed
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$study/oracle"
"$python" -B "$tools/reference.py" --output "$study/oracle" \
    --traces "$study/traces/n2_qual.jsonl" "$archive/traces/n32_s3.jsonl" "$archive/traces/n24_s3.jsonl" "$archive/traces/n12_s4.jsonl" \
    > "$study/oracle/runner.log" 2>&1 || exit 1
for mode in native-retained observe wait joined parked_read on_refusal; do
    H2_TRACE_OVERRIDE="$study/traces/n2_qual.jsonl" bash "$tools/study_replay.sh" "$mode" 2 3 17 qual || exit 1
done
