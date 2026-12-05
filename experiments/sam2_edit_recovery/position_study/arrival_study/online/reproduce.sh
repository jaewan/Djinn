#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 DJINN_IMPORT_MODE=managed
out=$(mktemp -d)
echo "Online admission results will be written to $out"
python -B "$here/study.py" "$out/campaign"
python -B "$here/grade.py" "$out/campaign" > "$out/summary.json"
python -m pytest -q "$here/test_online.py"
