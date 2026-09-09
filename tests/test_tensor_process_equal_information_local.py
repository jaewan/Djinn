"""LOCAL_LOOPBACK equal-information plants for the Tensor Process substitute.

Not a paper result. Timing is out of scope for these plants.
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

from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm
from tests.test_compiler_selective_capsule import TinyFrozenBackbone, _native_step


@pytest.fixture
def tiny_cpu_arm():
    device = torch.device("cpu")
    arm = ExplicitTensorProcessArm(device=device)
    torch.manual_seed(7)
    module = TinyFrozenBackbone().train()
    inputs = torch.randn(8, 4)
    target = torch.randint(0, 2, (8,))
    deployed = arm.deploy_module(module, (inputs,), target)
    return arm, deployed, inputs, target, module


def test_ei_plant_shared_text_tokens_invariant_in_n(tiny_cpu_arm):
    arm, _deployed, inputs, target, _module = tiny_cpu_arm
    tokens = None
    for count, session_id in enumerate(("s0", "s1", "s2", "s3"), start=1):
        adopted = arm.adopt(session_id)
        if tokens is None:
            tokens = adopted["text_storage_tokens"]
        else:
            assert adopted["text_storage_tokens"] == tokens
        inv = arm.physical_inventory()
        assert inv["unique_text_tokens"] == len(set(tokens.values()))
        assert inv["N_sessions"] == count
        assert inv["physical_state_bytes"] == inv["expected_steady_bytes"]
        if count in {1, 2, 4}:
            arm.execute(session_id, (inputs,), target)
    final = arm.physical_inventory()
    assert final["unique_text_tokens"] == len(set(tokens.values()))
    assert final["physical_state_bytes"] == final["expected_steady_bytes"]
    assert final["N_sessions"] == 4


def test_ei_plant_alias_clone_retains_one_storage_and_views(tiny_cpu_arm):
    arm, _deployed, _inputs, _target, _module = tiny_cpu_arm
    seed = arm._d_seed
    # Force an alias pair if the seed has at least one storage with two names.
    groups: dict[int, list[str]] = {}
    for name, tensor in seed.items():
        groups.setdefault(_storage_token_local(tensor), []).append(name)
    multi = next((names for names in groups.values() if len(names) >= 2), None)
    if multi is None:
        # Tiny may have no alias pair in D; plant still checks unique-storage clone.
        cloned = __import__(
            "djinn.server.compiler_selective_capsule", fromlist=["_clone_unique_storages"]
        )._clone_unique_storages(seed)
        assert len(_unique_tokens(cloned)) == len(_unique_tokens(seed))
        return
    a, b = multi[0], multi[1]
    assert _storage_token_local(seed[a]) == _storage_token_local(seed[b])
    cloned = __import__(
        "djinn.server.compiler_selective_capsule", fromlist=["_clone_unique_storages"]
    )._clone_unique_storages(seed)
    assert _storage_token_local(cloned[a]) == _storage_token_local(cloned[b])
    assert tuple(cloned[a].stride()) == tuple(seed[a].stride())
    assert int(cloned[a].storage_offset()) == int(seed[a].storage_offset())


def test_ei_plant_failure_before_publication_leaves_versions(tiny_cpu_arm):
    arm, _deployed, inputs, target, _module = tiny_cpu_arm
    adopted = arm.adopt("crash")
    versions = dict(adopted["logical_data_versions"])
    with pytest.raises(RuntimeError, match="before publication"):
        arm.execute("crash", (inputs,), target, inject_crash="before_publication")
    assert arm._sessions["crash"].versions == versions


def test_ei_plant_native_loss_match_two_steps(tiny_cpu_arm):
    arm, _deployed, inputs, target, _module = tiny_cpu_arm
    arm.adopt("oracle")
    from djinn.server.compiler_selective_capsule import _clone_unique_storages
    for _step in range(2):
        session = arm._sessions["oracle"]
        native = copy.deepcopy(arm._module_template)
        assert native is not None
        # Private clone so the native shadow cannot mutate session Data storages.
        shadow_d = _clone_unique_storages(session.active_d)
        arm._install_state(native, {**arm._text, **shadow_d})
        expected = _native_step(native, inputs, target)
        result = arm.execute("oracle", (inputs,), target)
        torch.testing.assert_close(result["loss"], expected, rtol=1e-7, atol=1e-8)


def _storage_token_local(tensor: torch.Tensor) -> int:
    from djinn.server.compiler_selective_capsule import _storage_token
    return _storage_token(tensor)


def _unique_tokens(tensors):
    from djinn.server.compiler_selective_capsule import _storage_token
    return {(_storage_token(t), int(t.untyped_storage().nbytes())) for t in tensors.values()}
