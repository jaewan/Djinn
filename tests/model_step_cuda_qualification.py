"""Run bounded real-CUDA KV handoff/phase ownership regressions."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.update(DJINN_TEST_COHORT_DEVICE='cuda', DJINN_KV_HOST_POOL_GB='0.01',
    DJINN_PERSISTENT_HOST_CAPACITY_GB='0.01', DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(128 * 1024**2),
    GENIE_VMU_LAZY_TEXT_BACKING='true', GENIE_VMU_TEXT_CAP_GB='0.25',
    GENIE_VMU_TEXT_RATIO='0.99', GENIE_VMU_DATA_RATIO='0.005',
    GENIE_VMU_STACK_RATIO='0.005', GENIE_VMU_SESSION_ARENA_MB='1')
import torch
import pytest

assert torch.cuda.is_available()
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, 1.5 * 1024**3 / total), 0)
raise SystemExit(pytest.main(['-q', 'tests/test_ws1d_kv_swap_cross_stream.py',
    'tests/test_owned_phase_gpu.py', 'tests/test_kv_completed_publication.py',
    '--basetemp', str(Path(sys.argv[1]) / 'scratch' / 'pytest')]))
