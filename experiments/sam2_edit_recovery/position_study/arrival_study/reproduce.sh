#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$study" rev-parse --show-toplevel)
cd "$repo"
out=$(mktemp -d)
echo "Writing arrival comparison to $out"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export DJINN_IMPORT_MODE=managed TQDM_DISABLE=1
unset CUDA_LAUNCH_BLOCKING PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
mkdir -p /tmp/djinn-resource-locks
python -m pytest -q tests/test_sam2_edit_recovery_workers.py "$study/../test_model_position_refs.py" \
  "$study/../../test_wire_masks.py" "$study/../../test_audit_receipts.py" "$study/../../reclaim_study/admission/test_preflight.py"
bash "$study/../qualify.sh" "$out/qualification" omission
for placement in resident offloaded; do
    python -B "$study/qualify_park.py" "$out/park_audit/$placement-keep" "$placement"
    python -B "$study/qualify_park.py" "$out/park_audit/$placement-drop" "$placement" --discard
done
python -B "$study/run.py" "$out/campaign"
python -B "$study/analyze.py" "$out/campaign" > "$out/summary.json"
