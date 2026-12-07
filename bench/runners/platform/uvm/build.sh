#!/usr/bin/env bash
# Build the managed-memory allocator shim (no root, no GPU needed to build).
# Usage: uvm/build.sh [CUDA_HOME]   -> uvm/libuvm_shim.so
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CUDA_HOME="${1:-${CUDA_HOME:-/usr/local/cuda-12.6}}"
gcc -O2 -shared -fPIC -std=c11 -Wall -Wextra \
    -I"$CUDA_HOME/include" "$HERE/uvm_shim.c" \
    -L"$CUDA_HOME/lib64/stubs" -lcuda \
    -o "$HERE/libuvm_shim.so"
echo "built $HERE/libuvm_shim.so against $CUDA_HOME (links libcuda.so.1 at run time)"
