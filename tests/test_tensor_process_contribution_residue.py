"""Plants for contribution-grade EI-cert replay and EI-trainable BN isolation.

Not a paper result. CUDA campaigns are separate.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tp.contribution_residue import isolation_campaign, replay_tie_campaign
from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm
from tests.test_compiler_selective_capsule import TinyFrozenBackbone


@pytest.fixture
def tiny_cpu():
    device = torch.device("cpu")
    torch.manual_seed(7)
    module = TinyFrozenBackbone().train()
    inputs = torch.randn(8, 4)
    target = torch.randint(0, 2, (8,))
    return device, module, inputs, target


def test_ei_cert_replays_same_request_id(tiny_cpu):
    device, module, inputs, target = tiny_cpu
    arm = ExplicitTensorProcessArm(
        device=device, enable_replay=True, writable_policy="certificate",
    )
    deployed = arm.deploy_module(copy.deepcopy(module), (inputs,), target)
    assert "bn.running_mean" in deployed["d_names"]
    arm.adopt("s")
    first = arm.execute("s", (inputs,), target, request_id="k0")
    assert first["replayed"] is False
    versions = dict(first["logical_data_versions"])
    second = arm.execute("s", (inputs,), target, request_id="k0")
    assert second["replayed"] is True
    assert second["logical_data_versions"] == versions


def test_ei_trainable_puts_bn_in_text_not_d(tiny_cpu):
    device, module, inputs, target = tiny_cpu
    arm = ExplicitTensorProcessArm(
        device=device, enable_replay=True, writable_policy="trainable",
    )
    deployed = arm.deploy_module(copy.deepcopy(module), (inputs,), target)
    assert deployed["d_names"] == ["fc.bias", "fc.weight"]
    assert "bn.running_mean" in deployed["r_names"]
    assert "bn.running_mean" not in deployed["d_names"]


def test_cpu_isolation_residue_present_on_tiny():
    payload = isolation_campaign(
        program="tiny", device=torch.device("cpu"), seed=20260821,
    )
    assert payload["djinn"]["b_bn_unchanged"] is True
    assert payload["ei_cert"]["b_bn_unchanged"] is True
    assert payload["djinn"]["bn_tokens_shared_across_sessions"] is False
    assert payload["ei_cert"]["bn_tokens_shared_across_sessions"] is False
    assert payload["ei_trainable"]["b_bn_unchanged"] is False
    assert payload["ei_trainable"]["bn_tokens_shared_across_sessions"] is True
    assert payload["decision"] == "RESIDUE_PRESENT"


def test_cpu_replay_tie_tiny():
    payload = replay_tie_campaign(
        program="tiny",
        device=torch.device("cpu"),
        seed=20260821,
        intended_steps=4,
        ack_loss_rate=0.5,
    )
    assert payload["retries"] >= 1
    assert payload["djinn"]["matches_native_K"] is True
    assert payload["ei_cert"]["matches_native_K"] is True
    assert payload["ei_cert"]["extra_applies"] == 0
    assert payload["decision"] == "REPLAY_TIE"
