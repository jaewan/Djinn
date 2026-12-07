#!/usr/bin/env bash
# Launch the agent-side engine of the composition baseline: vLLM 0.11.0 + LMCache 0.3.9.post2.
# USES THE GPU. Run only when the lead has the GPU (set GPU_OK=1). Not run during setup.
#
# Required env:
#   KV_BYTES        vLLM KV-cache size in bytes (derived from budget B; see README section 4)
#   HOST_POOL_GIB   LMCache CPU pool in GiB = the pinned host pool given to the other systems
#   GPU_UTIL        B_vllm / total device memory (vLLM 0.11 refuses to start if free < GPU_UTIL*total,
#                   even when --kv-cache-memory-bytes is set)
# Optional env:
#   PORT (8100), MAX_MODEL_LEN (8192), MAX_BATCHED (2048), EAGER (0|1),
#   MODEL (local Llama-3-8B snapshot), CUDA_MPS_PIPE_DIRECTORY/CUDA_MPS_LOG_DIRECTORY (set => run as MPS client)
set -euo pipefail
[[ "${GPU_OK:-0}" == "1" ]] || { echo "refusing: set GPU_OK=1 only when the GPU is free for this run" >&2; exit 2; }
: "${KV_BYTES:?set KV_BYTES}"; : "${HOST_POOL_GIB:?set HOST_POOL_GIB}"; : "${GPU_UTIL:?set GPU_UTIL}"

VENV=${VENV:?set VENV to the vLLM + LMCache virtualenv}
MODEL=${MODEL:-$HOME/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3-8B/snapshots/315b20096dc791d381d514deb5f8bd9c8d6d3061}
PORT=${PORT:-8100}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
MAX_BATCHED=${MAX_BATCHED:-2048}

# LMCache: local CPU backend only, sized to the shared host-pool budget; keep decode KV so a
# session's whole history (prompt + generated turns) is reusable on the next turn.
export LMCACHE_LOCAL_CPU=True
export LMCACHE_MAX_LOCAL_CPU_SIZE="$HOST_POOL_GIB"
export LMCACHE_CHUNK_SIZE=256
export LMCACHE_SAVE_DECODE_CACHE=True
export LMCACHE_LOCAL_DISK=
export LMCACHE_REMOTE_URL=
export LMCACHE_USE_LAYERWISE=False
export LMCACHE_CACHE_POLICY=LRU
# Ampere: use the FA2 backend shipped in the wheel (no FlashInfer JIT / nvcc at runtime).
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

EXTRA=()
[[ "${EAGER:-0}" == "1" ]] && EXTRA+=(--enforce-eager)

exec "$VENV/bin/vllm" serve "$MODEL" \
  --served-model-name llama3-8b \
  --host 127.0.0.1 --port "$PORT" \
  --dtype float16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --kv-cache-memory-bytes "$KV_BYTES" \
  --enable-prefix-caching \
  --enable-chunked-prefill --max-num-batched-tokens "$MAX_BATCHED" \
  --max-num-seqs 256 \
  --seed 0 \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
  --disable-log-requests \
  "${EXTRA[@]}"
