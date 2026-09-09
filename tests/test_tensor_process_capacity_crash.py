"""Plants for unshared-Text inventory and ack-loss exactly-once vs EI explicit.

Not a paper result. CUDA capacity/OOM is the campaign, not these plants.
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

from experiments.tp.capacity_crash import (
    crash_goodput,
    djinn_adopt,
    djinn_execute,
    make_runtime,
)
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


def test_unshared_text_tokens_grow_shared_tokens_do_not(tiny_cpu):
    device, module, inputs, target = tiny_cpu
    shared = ExplicitTensorProcessArm(device=device, share_text=True)
    unshared = ExplicitTensorProcessArm(device=device, share_text=False)
    shared.deploy_module(copy.deepcopy(module), (inputs,), target)
    unshared.deploy_module(copy.deepcopy(module), (inputs,), target)
    shared_tokens = None
    unshared_counts = []
    for index in range(4):
        shared.adopt(f"s{index}")
        unshared.adopt(f"u{index}")
        s_inv = shared.physical_inventory()
        u_inv = unshared.physical_inventory()
        if shared_tokens is None:
            shared_tokens = s_inv["unique_text_tokens"]
        assert s_inv["unique_text_tokens"] == shared_tokens
        assert s_inv["physical_state_bytes"] == s_inv["expected_steady_bytes"]
        unshared_counts.append(u_inv["unique_text_tokens"])
        assert u_inv["physical_state_bytes"] == u_inv["expected_unshared_bytes"]
    assert unshared_counts[0] == shared_tokens
    assert unshared_counts[-1] == 4 * shared_tokens
    assert unshared_counts == [shared_tokens * n for n in (1, 2, 3, 4)]


def test_ack_loss_djinn_replays_ei_double_applies(tiny_cpu):
    device, module, inputs, target = tiny_cpu
    runtime, sessions = make_runtime(device)
    try:
        deployed = runtime.deploy_module(copy.deepcopy(module), (inputs,), target)
        adopted = djinn_adopt(
            runtime, sessions, session_id="retry", deployed=deployed,
        )
        versions = dict(adopted["logical_data_versions"])
        first = djinn_execute(
            runtime, session_id="retry", deployed=deployed, adopted=adopted,
            versions=versions, request_id="step-0", inputs=(inputs,), target=target,
        )
        assert first["replayed"] is False
        replay = djinn_execute(
            runtime, session_id="retry", deployed=deployed, adopted=adopted,
            versions=versions, request_id="step-0", inputs=(inputs,), target=target,
        )
        assert replay["replayed"] is True
        assert replay["logical_data_versions"] == first["logical_data_versions"]
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()

    ei = ExplicitTensorProcessArm(device=device)
    ei.deploy_module(copy.deepcopy(module), (inputs,), target)
    ei.adopt("retry")
    ei.execute("retry", (inputs,), target)
    after_one = dict(ei._sessions["retry"].versions)
    ei.execute("retry", (inputs,), target)
    after_two = dict(ei._sessions["retry"].versions)
    assert all(after_two[name] == after_one[name] + 1 for name in after_one)


def test_ack_loss_pattern_djinn_matches_native_k_ei_does_not():
    payload = crash_goodput(
        program="tiny",
        device=torch.device("cpu"),
        seed=20260821,
        intended_steps=4,
        ack_loss_rate=0.5,
    )
    assert payload["retries"] >= 1
    assert payload["djinn"]["matches_native_K"] is True
    assert payload["djinn"]["extra_applies"] == 0
    assert payload["ei_explicit"]["matches_native_K"] is False
    assert payload["ei_explicit"]["extra_applies"] == payload["retries"]
    assert payload["decision"] == "DJINN_EXACTLY_ONCE_EI_DOUBLE_APPLIES"
