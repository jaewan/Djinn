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
source_tag=$1
tenants=$2
seed=$3
label=${4:-}
case "$source_tag" in
    frozen) source_dir=${H2_FROZEN_SOURCE:?set H2_FROZEN_SOURCE to the frozen runtime checkout}; expected=d5c85e8 ;;
    merged) source_dir=${H2_MERGED_SOURCE:?set H2_MERGED_SOURCE to the original merged runtime checkout}; expected=37ae5e9 ;;
    *) exit 2 ;;
esac
source_dir=$(realpath "$source_dir")
test "${NSWEEP_LOCKED:-}" = 1
test "$(git -C "$source_dir" rev-parse --short HEAD)" = "$expected"
test -z "$(git -C "$source_dir" status --porcelain)"
mkdir -p "$study/runs" "$study/diagnostics"
if [[ "$source_tag-$tenants-$seed" = frozen-32-3 && ! -e "$study/preflight.exit" ]]; then
    # This separate qualification uses its own fresh processes and evidence.
    # Its failure must never suppress the independent frozen control.
    rc=0
    bash "$tools/preflight.sh" > "$study/preflight.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$study/preflight.exit"
fi
run="$study/runs/$source_tag-n$tenants-s$seed${label:+-$label}"
mkdir "$run"
"$python" -B "$tools/environment.py" > "$run/host-before.json"
date -u -Is > "$run/started.txt"
cd "$archive/harness_0a0a276"
export PYTHONPATH="$PWD:$source_dir"
set +e
"$python" -B -m runners.djinn.runner \
    --trace "$archive/traces/n${tenants}_s${seed}.jsonl" --out "$run/results.jsonl" \
    --source "$source_dir" --budget-gb 24 --host-pool-gb 40 --probe \
    --text-cap-gb 15.05 --hbm-margin-gb 1.0 --patch-mode stored \
    --capture-return-max-mb 256 > "$run/runner.log" 2>&1
status=$?
set -e
printf '%s\n' "$status" > "$run/exit"
date -u -Is > "$run/ended.txt"
"$python" -B "$tools/environment.py" > "$run/host-after.json"
exit "$status"
