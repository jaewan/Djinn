"""Unit checks for the six natural-workload acceptance runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


_PATH = Path(__file__).resolve().parents[1] / "scripts" / "djinn_six_natural_workloads.py"
_SPEC = importlib.util.spec_from_file_location("six_natural_runner", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNNER)


def test_inventory_counts_aliased_storage_once():
    tensor = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    result = _RUNNER._inventory({"base": tensor, "view": tensor[:, 1:]})
    assert result["tensor_count"] == 2
    assert result["logical_tensor_bytes"] == (16 + 12) * 4
    assert result["unique_storage_count"] == 1
    assert result["unique_storage_bytes"] == 16 * 4


def test_tensor_digest_and_close_cover_nested_state():
    left = {"state": [torch.arange(4), (torch.tensor([1.0]),)]}
    right = {"state": [torch.arange(4), (torch.tensor([1.0]),)]}
    _RUNNER._assert_roots_close(left, right)
    assert _RUNNER._tensor_digest(left) == _RUNNER._tensor_digest(right)
    right["state"][1][0].add_(1)
    assert _RUNNER._tensor_digest(left) != _RUNNER._tensor_digest(right)


def test_dqn_definition_loader_ignores_plotting_and_environment_imports(tmp_path):
    source = tmp_path / "dqn.py"
    source.write_text(
        "import math\n"
        "import matplotlib\n"
        "import gymnasium as gym\n"
        "from collections import namedtuple, deque\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n"
        "Transition = namedtuple('Transition', ('state',))\n"
        "class ReplayMemory:\n"
        "    pass\n"
        "class DQN(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return F.relu(x)\n"
        "def optimize_model():\n"
        "    return math.exp(0)\n"
        "raise RuntimeError('top-level execution must not run')\n"
    )
    namespace = _RUNNER._load_dqn_definitions(source)
    assert set(("ReplayMemory", "DQN", "optimize_model", "Transition")).issubset(namespace)
    assert namespace["optimize_model"]() == 1.0
