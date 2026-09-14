"""Repository-wide test isolation for process-global PyTorch settings."""

from __future__ import annotations

import os

# cuBLAS reads this when its CUDA context is initialized. Several GPU oracles
# deliberately enable deterministic algorithms, so set it before test modules
# import torch and initialize CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch


@pytest.fixture(autouse=True)
def _restore_process_global_torch_modes():
    """Keep deterministic/TF32 choices made by one test out of later tests."""

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cuda_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cuda.matmul.allow_tf32 = cuda_matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
