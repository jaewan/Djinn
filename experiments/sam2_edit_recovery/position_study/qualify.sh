#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?new output directory}
mode=${2:-shared}
case "$mode" in
  shared) grid=(--model-positions) ;;
  baseline) grid=() ;;
  host) grid=(--omit-model-positions --host-continuations) ;;
  omission) grid=(--omit-model-positions) ;;
  *) exit 2 ;;
esac
mkdir -p "$(dirname "$out")"
mkdir "$out"
exec 8>/tmp/djinn-resource-locks/host-performance.lock
flock -x 8
exec 9>/tmp/djinn-resource-locks/gpu0.lock
flock -x 9
export CUDA_VISIBLE_DEVICES=0
python -B -c 'import json; from reproduce import source_identity; print(json.dumps(source_identity(), indent=2))' > "$out/source.json"
for placement in resident offloaded; do
  qual="results/qualified_$placement"
  flags=()
  if [[ $placement == offloaded ]]; then flags+=(--offload-video-to-cpu --offload-state-to-cpu); fi
  python -B run_comparison.py "${grid[@]}" --inputs "$qual/inputs" --out "$out/$placement" \
    --device cuda:0 --repeat 1 "${flags[@]}" > "$out/$placement.log" 2>&1
  python -B audit_receipts.py --results "$out/$placement" --oracle "$qual/oracle.json" --repeat 1 \
    --out "$out/$placement/audit.json"
done
