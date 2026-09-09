#!/bin/bash
# Run a client with the GPU genuinely unreachable, not merely unconfigured.
#
# M0 requirement 1 rejects CUDA_VISIBLE_DEVICES="" on a CUDA-enabled install as a
# weaker smoke test. A CPU-only wheel fixes the library half; this fixes the
# device half without needing a container or root, by entering a user+mount
# namespace and bind-mounting an empty regular FILE over every /dev/nvidia* node
# and over nvidia-smi. The device paths then resolve to a zero-length regular
# file rather than a character device, so no ioctl can reach the driver, and
# nvidia-smi cannot execute at all. (An empty directory cannot be bind-mounted
# over a device node -- the types must match -- which is why this uses a file.)
#
# Nothing on the host is modified: every mount is private to the namespace.
#
# Usage:
#   DJINN_CPU_CLIENT_PYTHON=/path/to/cpu-only/bin/python \
#     scripts/asplos_cpu_only_client.sh -c 'import torch; ...'
#
# The wrapper is argv-transparent, so it can be passed anywhere an interpreter
# path is expected (for example --client-python).
set -euo pipefail

: "${DJINN_CPU_CLIENT_PYTHON:?set DJINN_CPU_CLIENT_PYTHON to a CPU-only-wheel interpreter}"

MASK="$(mktemp)"
export MASK
export DJINN_CPU_CLIENT_PYTHON

exec unshare --map-root-user --mount --propagation private bash -c '
  shopt -s nullglob
  for dev in /dev/nvidia*; do
    mount --bind "$MASK" "$dev" 2>/dev/null || true
  done
  if [ -e /usr/bin/nvidia-smi ]; then
    mount --bind "$MASK" /usr/bin/nvidia-smi 2>/dev/null || true
  fi
  exec "$DJINN_CPU_CLIENT_PYTHON" "$@"
' bash "$@"
