"""Contract tests for the independent matched network-actor baseline."""

import pytest
import torch

from djinn.core.secure_serializer import SecureSerializer
from djinn.evaluation.matched_network_actor import (
    ActorProtocolError,
    ActorTransitionCollisionError,
    MatchedActorState,
)
from djinn.evaluation.real_state_protocol import initial_transition_digest


def _gru_fixture():
    generator = torch.Generator().manual_seed(91)
    tensors = {
        "hidden": torch.zeros(2, 4),
        "weight_ih": torch.randn(12, 3, generator=generator),
        "weight_hh": torch.randn(12, 4, generator=generator),
        "bias_ih": torch.randn(12, generator=generator),
        "bias_hh": torch.randn(12, generator=generator),
    }
    inputs = [torch.randn(2, 3, generator=generator) for _ in range(2)]
    initial_chain = initial_transition_digest(
        "gru",
        config={"batch": 2, "input_width": 3, "hidden_width": 4, "steps": 2},
        constants={name: value for name, value in tensors.items() if name != "hidden"},
    )
    return tensors, inputs, initial_chain


def _init(actor, tensors, initial_chain):
    return actor.initialize(
        {
            "session_id": "actor-test",
            "workload": "gru",
            "tensors": tensors,
            "initial_chain_digest": initial_chain,
        }
    )


def _batch(inputs, initial_chain):
    return {
        "session_id": "actor-test",
        "prior_chain_digest": initial_chain,
        "steps": [
            {
                "transition_id": "step-0",
                "expected_versions": {"hidden": 0},
                "chain_step": 0,
                "input_names": ["input"],
            },
            {
                "transition_id": "step-1",
                "expected_versions": {"hidden": 1},
                "chain_step": 1,
                "input_names": ["input"],
            },
        ],
        "input_tensors": {"0:input": inputs[0], "1:input": inputs[1]},
    }


def test_actor_executes_exact_state_and_replays_without_republication():
    tensors, inputs, initial_chain = _gru_fixture()
    expected = tensors["hidden"]
    for value in inputs:
        expected = torch._VF.gru_cell(
            value,
            expected,
            tensors["weight_ih"],
            tensors["weight_hh"],
            tensors["bias_ih"],
            tensors["bias_hh"],
        )
    actor = MatchedActorState(torch.device("cpu"))
    assert _init(actor, tensors, initial_chain)["versions"] == {"hidden": 0}
    request = _batch(inputs, initial_chain)
    receipt = actor.execute_batch(request)
    assert receipt["versions"] == {"hidden": 2}
    assert receipt["replayed_steps"] == 0
    assert len(receipt["receipts"]) == 2
    assert torch.equal(actor.tensors["hidden"], expected)

    replay = actor.execute_batch(request)
    assert replay["replayed_steps"] == 2
    assert actor.versions == {"hidden": 2}
    assert torch.equal(actor.tensors["hidden"], expected)

    changed = dict(request)
    changed["input_tensors"] = dict(request["input_tensors"])
    changed["input_tensors"]["0:input"] = inputs[0].clone()
    changed["input_tensors"]["0:input"].view(-1)[0] += 1
    with pytest.raises(ActorTransitionCollisionError):
        actor.execute_batch(changed)

    closed = actor.close()
    assert torch.equal(closed["tensors"]["hidden"], expected)
    assert closed["versions"] == {"hidden": 2}
    assert closed["entries"] == 0
    assert actor.stats() == {"entries": 0, "closed": True}


def test_actor_validates_entire_batch_before_first_publication():
    tensors, inputs, initial_chain = _gru_fixture()
    actor = MatchedActorState(torch.device("cpu"))
    _init(actor, tensors, initial_chain)
    request = _batch(inputs, initial_chain)
    request["steps"][1]["expected_versions"] = {"hidden": 7}
    with pytest.raises(ActorProtocolError, match="version conflict"):
        actor.execute_batch(request)
    assert actor.versions == {"hidden": 0}
    assert actor.receipts == {}
    assert torch.equal(actor.tensors["hidden"], tensors["hidden"])


def test_actor_flattened_tensor_map_uses_safe_serializer_roundtrip():
    tensors = {
        "0:input": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "1:input": torch.arange(6, 12, dtype=torch.float32).reshape(2, 3),
    }
    request = {
        "type": "MATCHED_ACTOR_BATCH",
        "input_tensors": tensors,
        "steps": [{"input_names": ["input"]}, {"input_names": ["input"]}],
    }
    restored = SecureSerializer.deserialize_request(
        SecureSerializer.serialize_request(request)
    )
    assert set(restored["input_tensors"]) == set(tensors)
    assert all(
        torch.equal(restored["input_tensors"][name], tensors[name])
        for name in tensors
    )
