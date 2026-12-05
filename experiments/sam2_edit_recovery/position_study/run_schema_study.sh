#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$study" rev-parse --show-toplevel)
if [[ $# -eq 0 ]]; then
    out=$(mktemp -d)
else
    out=$(realpath -m "$1")
    mkdir "$out"
fi
echo "Saving A40 evidence to $out"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export DJINN_IMPORT_MODE=managed TQDM_DISABLE=1
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF CUDA_LAUNCH_BLOCKING
mkdir -p /tmp/djinn-resource-locks "$out/reload"
python -m pytest -q tests/test_sam2_edit_recovery_workers.py \
    "$study/test_model_position_refs.py" "$study/../test_audit_receipts.py" \
    "$study/../test_wire_masks.py" "$study/../reclaim_study/admission/test_preflight.py"
bash "$study/qualify.sh" "$out/qualification" omission
python -B "$study/schema_compare.py" "$out/campaign"
cp "$out/qualification/source.json" "$out/reload/source.json"
for placement in resident offloaded; do
    for cap in 1536 1000 900; do
        python -B "$study/reload_probe.py" "$out/reload/$placement-$cap.json" "$placement" "$cap"
    done
    for cap in 1536 1000 900; do
        python -B "$study/reload_probe.py" "$out/reload/$placement-$cap-park.json" "$placement" "$cap" --park
    done
    python -B "$study/reload_probe.py" "$out/reload/$placement-900-drain.json" "$placement" 900 --drain
done
for block in 1 2; do
    for placement in resident offloaded; do
        policies=(park hold)
        if [[ "$block-$placement" == "1-offloaded" || "$block-$placement" == "2-resident" ]]; then policies=(hold park); fi
        for policy in "${policies[@]}"; do
            flags=(--peer-work)
            if [[ "$policy" == park ]]; then flags+=(--park); fi
            python -B "$study/reload_probe.py" "$out/reload/$placement-1000-live-$policy-$block.json" "$placement" 1000 "${flags[@]}"
        done
    done
done
python -B "$study/summarize_reload.py" "$out/reload" > "$out/reload/summary.json"
python -B "$study/analyze_schema.py" "$out" > "$out/summary.json"
