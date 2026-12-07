"""CPU-only import check for the composition venv (no CUDA context is created).

Run:
  CUDA_VISIBLE_DEVICES='' <composition venv>/bin/python check_env.py
Refuses to run if CUDA_VISIBLE_DEVICES is not the empty string.
"""
import os
import sys

if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    sys.exit("refusing: set CUDA_VISIBLE_DEVICES='' (import check must not touch the GPU)")

from importlib.metadata import version

import torch

print(f"python {sys.version.split()[0]}")
print(f"torch {torch.__version__} (CUDA build {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}), "
      f"cuda.is_available()={torch.cuda.is_available()} (expected False here)")
for pkg in ("vllm", "lmcache", "transformers", "tokenizers", "triton", "xformers",
            "nnsight", "cupy-cuda12x", "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"):
    print(f"{pkg} {version(pkg)}")

import vllm._C  # noqa: F401  compiled kernels load (no launch)
import vllm.vllm_flash_attn  # noqa: F401
import lmcache.c_ops  # noqa: F401  LMCache CUDA extension ABI matches torch 2.8
from lmcache.integration.vllm import vllm_v1_adapter  # noqa: F401
from lmcache.v1.config import LMCacheEngineConfig  # noqa: F401
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import lmcache_connector  # noqa: F401

assert "LMCacheConnectorV1" in KVConnectorFactory._registry, "LMCacheConnectorV1 not registered"
import nnsight  # noqa: F401
from nnsight import LanguageModel  # noqa: F401

assert not torch.cuda.is_initialized(), "CUDA was initialized; this check must stay CPU-only"
print("OK: all imports succeeded; CUDA not initialized")
