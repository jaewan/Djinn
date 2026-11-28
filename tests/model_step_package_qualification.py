"""Build the installed package in monitored scratch and test its public API."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pytest

raise SystemExit(pytest.main(['-q',
    'tests/test_package_public_contract.py::test_installed_model_step_api_is_gpu_free',
    'tests/test_deployment_profile_public_gpu.py::test_installed_profile_cli_preserves_child_contract_without_cuda',
    '--basetemp', str(Path(sys.argv[1]) / 'scratch' / 'pytest')]))
