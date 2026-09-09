#!/usr/bin/env bash

set -euo pipefail

timestamp() {
  date -u +"%Y-%m-%dT%H:%M:%SZ"
}

log() {
  printf '[%s] %s\n' "$(timestamp)" "$*" >&2
}

repo_root() {
  if [[ -n "${REPO_DIR:-}" ]]; then
    printf '%s\n' "$REPO_DIR"
  else
    git rev-parse --show-toplevel
  fi
}

activate_venv_if_present() {
  local root="$1"
  if [[ -z "${VIRTUAL_ENV:-}" && -f "$root/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$root/.venv/bin/activate"
  fi
}

require_command() {
  local command_name="$1"
  if ! command -v "$command_name" >/dev/null 2>&1; then
    log "Required command not found: $command_name"
    exit 127
  fi
}

gpu_name() {
  local gpu_id="${1:-0}"
  nvidia-smi --query-gpu=name --format=csv,noheader -i "$gpu_id" | head -n1 | sed 's/^ *//;s/ *$//'
}

gpu_memory_mib() {
  local gpu_id="${1:-0}"
  nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$gpu_id" | head -n1 | tr -d ' '
}

gpu_memory_gb() {
  local gpu_id="${1:-0}"
  python3 - "$gpu_id" <<'PY'
import subprocess
import sys

gpu_id = sys.argv[1]
out = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
        "-i",
        gpu_id,
    ],
    text=True,
)
mib = float(out.strip().splitlines()[0])
print(f"{mib / 1024:.1f}")
PY
}

require_a100_gpu() {
  local gpu_id="${1:-0}"
  require_command nvidia-smi
  local name
  name="$(gpu_name "$gpu_id")"
  local mem_mib
  mem_mib="$(gpu_memory_mib "$gpu_id")"
  log "Selected GPU $gpu_id: $name (${mem_mib} MiB)"
  if [[ "$name" != *"A100"* && "${ALLOW_NON_A100:-0}" != "1" ]]; then
    log "Expected an NVIDIA A100. Set ALLOW_NON_A100=1 only for dry runs."
    exit 2
  fi
  export CUDA_VISIBLE_DEVICES="$gpu_id"
}

choose_ring_buffer_gb() {
  local gpu_id="${1:-0}"
  local model_id="${2:-}"
  python3 - "$gpu_id" "$model_id" <<'PY'
import subprocess
import sys

gpu_id = sys.argv[1]
model_id = sys.argv[2].lower()
out = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
        "-i",
        gpu_id,
    ],
    text=True,
)
mem_gb = float(out.strip().splitlines()[0]) / 1024.0
reserve_gb = 8.0 if mem_gb >= 70.0 else 6.0
usable = max(4.0, mem_gb - reserve_gb)

if "70b" in model_id:
    # Keep the workload oversubscribed while using the extra A100 VRAM.
    rb = min(usable, 72.0)
elif "13b" in model_id:
    # Force fractional residency even though 13B may fit on A100.
    rb = min(20.0, usable)
else:
    rb = min(max(usable * 0.70, 8.0), usable)

print(f"{rb:.1f}")
PY
}

port_is_open() {
  local host="$1"
  local port="$2"
  python3 - "$host" "$port" <<'PY'
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(0.5)
try:
    sock.connect((host, port))
except OSError:
    sys.exit(1)
else:
    sys.exit(0)
finally:
    sock.close()
PY
}

wait_for_port() {
  local host="$1"
  local port="$2"
  local timeout_seconds="${3:-120}"
  local start
  start="$(date +%s)"
  while ! port_is_open "$host" "$port"; do
    if (( $(date +%s) - start >= timeout_seconds )); then
      log "Timed out waiting for $host:$port"
      return 1
    fi
    sleep 1
  done
}

start_djinn_server_if_needed() {
  local root="$1"
  local host="${2:-127.0.0.1}"
  local port="${3:-5556}"
  local gpu_id="${4:-0}"
  local log_file="${5:-$root/results/a100_pipeline/server.log}"
  local ring_buffer_gb="${6:-48.0}"

  if port_is_open "$host" "$port"; then
    log "Using existing Djinn server on $host:$port"
    export DJINN_SERVER_STARTED_BY_SCRIPT=0
    return 0
  fi

  mkdir -p "$(dirname "$log_file")"
  log "Starting Djinn server on $host:$port"
  (
    cd "$root"
    python3 -m djinn.server.server_main \
      --host "$host" \
      --port "$port" \
      --gpu "$gpu_id" \
      --log-level "${DJINN_SERVER_LOG_LEVEL:-info}" \
      --max-vram-gb "$(gpu_memory_gb "$gpu_id")" \
      --ring-buffer \
      --ring-buffer-gb "$ring_buffer_gb" \
      --ring-buffer-workers "${DJINN_RING_BUFFER_WORKERS:-1}" \
      --enable-semantic-scheduler \
      --host-swap-pool-gb "${DJINN_HOST_SWAP_POOL_GB:-64}" \
      --enable-breakpoints \
      --checkpoint-pool-gb "${DJINN_CHECKPOINT_POOL_GB:-64}" \
      >"$log_file" 2>&1
  ) &
  export DJINN_SERVER_PID=$!
  export DJINN_SERVER_STARTED_BY_SCRIPT=1
  wait_for_port "$host" "$port" "${DJINN_SERVER_START_TIMEOUT:-180}"
  log "Djinn server is ready; log: $log_file"
}

stop_djinn_server_if_started() {
  if [[ "${DJINN_SERVER_STARTED_BY_SCRIPT:-0}" == "1" && -n "${DJINN_SERVER_PID:-}" ]]; then
    log "Stopping Djinn server pid $DJINN_SERVER_PID"
    kill "$DJINN_SERVER_PID" >/dev/null 2>&1 || true
    wait "$DJINN_SERVER_PID" >/dev/null 2>&1 || true
  fi
}

require_clean_worktree() {
  local root="$1"
  if [[ -n "$(git -C "$root" status --porcelain)" ]]; then
    log "Worktree is not clean. Commit, stash, or set ALLOW_DIRTY=1 after reviewing:"
    git -C "$root" status --short >&2
    if [[ "${ALLOW_DIRTY:-0}" != "1" ]]; then
      exit 3
    fi
  fi
}

