#!/usr/bin/env bash
# Share the existing A40 campaign locks and the physical device UUID lock.
set -euo pipefail
locks=/tmp/djinn-resource-locks
uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
mkdir -p "$locks"
exec 3>>"$locks/host-performance.lock" 4>>"$locks/gpu0.lock" 5>>"$locks/gpu0-a40.lock" 6>>"$locks/$uuid.lock"
for fd in 3 4 5 6; do
    flock -n "$fd" || { echo "GPU lock busy" >&2; exit 3; }
done
owners=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$owners" ]]; then
    echo "GPU 0 has an active compute owner" >&2
    exit 3
fi
export NSWEEP_LOCKED=1
exec "$@"
