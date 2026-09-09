"""H-GSC1 guarded native capsule correctness and defect plants."""

from __future__ import annotations

import copy

import pytest
import torch

import djinn.server.guarded_semantic_capsule as capsule_module
from djinn.server.guarded_semantic_capsule import (
    CapsuleEffectMismatch,
    CapsuleGuardMismatch,
    ExternalEffectsNotCertified,
    GuardedCapsuleError,
    GuardedSemanticCapsule,
    capture_dynamo_region,
)


class TinyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(6.0).reshape(2, 3))

    def forward(self, x):
        return x.mm(self.weight.t())


def mutating_body(module, state, x):
    output = module(x)
    with torch.no_grad():
        module.weight.add_(0.25)
        state["total"].add_(output.sum())
    return output


def failing_body(module, state, x):
    del state, x
    with torch.no_grad():
        module.weight.add_(100)
    raise RuntimeError("planted failure after mutation")


def alias_state_body(module, state, x):
    del module, x
    state["view"].add_(1)
    return state["base"]


def persistent_alias_escape_body(module, state, x):
    del module, x
    state["view"] = state["view"].clone()
    return state["base"].sum()


def persistent_key_escape_body(module, state, x):
    del module, x
    state["new"] = state["base"].clone()
    return state["base"].sum()


def persistent_same_topology_replacement_body(module, state, x):
    del module, x
    state["only"] = state["only"].clone()
    return state["only"].sum()


def conditional_module_write(module, state, x):
    del state
    if bool(x.item()):
        with torch.no_grad():
            module.weight.add_(1)
    return module.weight.sum().detach()


def data_dependent_trace(module, state, x):
    del state
    if bool(x.item()):
        return module.weight.sum() + 1
    return module.weight.sum() * 2


def planted_cached_write_escape(module, state, selector):
    with torch.no_grad():
        if bool(selector.item()):
            module.weight.add_(1)
        else:
            state["total"].add_(1)
    return module.weight.sum().detach()


def lstm_forward_body(module, state, x):
    output, (hidden, cell) = module(x, (state["hidden"], state["cell"]))
    with torch.no_grad():
        state["hidden"].copy_(hidden)
        state["cell"].copy_(cell)
    return output


def test_external_effect_certification_is_explicit_and_fail_closed():
    with pytest.raises(ExternalEffectsNotCertified):
        GuardedSemanticCapsule(
            module=TinyModule(), persistent_state={"total": torch.zeros(())},
            body=mutating_body, example_inputs=(torch.ones(2, 3),),
        )


def test_double_buffered_commit_versions_effects_and_replay():
    module = TinyModule()
    capsule = GuardedSemanticCapsule(
        module=module, persistent_state={"total": torch.zeros(())},
        body=mutating_body, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True, allow_guard_variants=False,
    )
    before = capsule.module.weight.detach().clone()
    output, receipt = capsule.execute(torch.ones(2, 3), request_id="request-1")
    assert output.shape == (2, 2)
    assert torch.equal(capsule.module.weight, before + 0.25)
    assert capsule.persistent_state["total"].item() == output.sum().item()
    assert "parameter:weight" in receipt.changed
    assert "state:total" in receipt.changed
    assert receipt.versions_after["parameter:weight"] == 1
    assert any(op.operator == "aten::add_.Tensor" for op in receipt.operations)

    with torch.no_grad():
        output.add_(1000)
    replay_output, replay = capsule.execute(
        torch.ones(2, 3), request_id="request-1",
    )
    assert replay.replayed is True
    assert not torch.equal(replay_output, output)
    assert torch.equal(capsule.module.weight, before + 0.25)
    with pytest.raises(GuardedCapsuleError, match="request identity reused"):
        capsule.execute(
            torch.zeros(2, 3), request_id="request-1",
            expected_versions=receipt.versions_before,
        )


def test_failure_after_mutation_does_not_change_authoritative_slot():
    module = TinyModule()
    capsule = GuardedSemanticCapsule(
        module=module, persistent_state={"total": torch.zeros(())},
        body=failing_body, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    before = capsule.module.weight.detach().clone()
    versions = capsule.versions
    with pytest.raises(RuntimeError, match="planted failure"):
        capsule.execute(torch.ones(2, 3), request_id="failure")
    assert torch.equal(capsule.module.weight, before)
    assert capsule.versions == versions


def test_persistent_state_clone_preserves_alias_topology_and_versions():
    base = torch.arange(12.0).reshape(3, 4)
    view = base.t().narrow(0, 1, 2)
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"base": base, "view": view},
        body=alias_state_body, example_inputs=(torch.zeros(()),),
        certified_no_external_effects=True,
    )
    output, receipt = capsule.execute(torch.zeros(()), request_id="alias-state")
    committed = capsule.persistent_state
    assert committed["base"].untyped_storage()._cdata == committed["view"].untyped_storage()._cdata
    assert torch.equal(output, committed["base"])
    assert output.untyped_storage()._cdata != committed["base"].untyped_storage()._cdata
    output.add_(1000)
    assert not torch.equal(output, committed["base"])
    assert {"state:base", "state:view"} <= set(receipt.changed)
    assert receipt.versions_after["state:base"] == 1
    assert receipt.versions_after["state:view"] == 1


@pytest.mark.parametrize(
    "body", [persistent_alias_escape_body, persistent_key_escape_body],
)
def test_persistent_topology_escape_is_discarded_before_publication(body):
    base = torch.arange(12.0).reshape(3, 4)
    view = base.t().narrow(0, 1, 2)
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"base": base, "view": view},
        body=body, example_inputs=(torch.zeros(()),),
        certified_no_external_effects=True,
    )
    committed = capsule.persistent_state
    before_base = committed["base"].clone()
    before_versions = capsule.versions
    before_group = committed["base"].untyped_storage()._cdata
    assert committed["view"].untyped_storage()._cdata == before_group

    with pytest.raises(CapsuleEffectMismatch, match="topology changed"):
        capsule.execute(torch.zeros(()), request_id=f"topology-{body.__name__}")

    assert capsule.versions == before_versions
    assert set(capsule.persistent_state) == {"base", "view"}
    assert torch.equal(capsule.persistent_state["base"], before_base)
    assert capsule.persistent_state["base"].untyped_storage()._cdata == before_group
    assert capsule.persistent_state["view"].untyped_storage()._cdata == before_group


def test_same_topology_storage_replacement_is_discarded_before_publication():
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"only": torch.arange(4.0)},
        body=persistent_same_topology_replacement_body,
        example_inputs=(torch.zeros(()),), certified_no_external_effects=True,
    )
    committed = capsule.persistent_state["only"]
    before_token = committed.untyped_storage()._cdata
    before_versions = capsule.versions

    with pytest.raises(CapsuleEffectMismatch, match="storage changed"):
        capsule.execute(torch.zeros(()), request_id="same-topology-replacement")

    assert capsule.versions == before_versions
    assert torch.equal(capsule.persistent_state["only"], torch.arange(4.0))
    assert capsule.persistent_state["only"].untyped_storage()._cdata == before_token


def test_output_construction_failure_cannot_publish_or_train_effect_cache(monkeypatch):
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"total": torch.zeros(())},
        body=mutating_body, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    before = capsule.module.weight.detach().clone()
    versions = capsule.versions

    def fail_output(_value):
        raise RuntimeError("planted output construction failure")

    original = capsule_module._clone_output_tree
    monkeypatch.setattr(capsule_module, "_clone_output_tree", fail_output)
    with pytest.raises(RuntimeError, match="output construction"):
        capsule.execute(torch.ones(2, 3), request_id="output-failure")
    assert torch.equal(capsule.module.weight, before)
    assert capsule.versions == versions
    assert capsule._effect_signatures == {}

    monkeypatch.setattr(capsule_module, "_clone_output_tree", original)
    capsule.execute(torch.ones(2, 3), request_id="output-success")
    assert capsule.versions["parameter:weight"] == 1


def test_replay_entry_limit_refuses_new_publication_but_preserves_replay():
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"total": torch.zeros(())},
        body=mutating_body, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True, max_replay_entries=1,
    )
    output, first = capsule.execute(torch.ones(2, 3), request_id="bounded-first")
    committed_weight = capsule.module.weight.detach().clone()
    committed_versions = capsule.versions

    replay_output, replay = capsule.execute(
        torch.ones(2, 3), request_id="bounded-first",
    )
    assert replay.replayed is True
    assert torch.equal(replay_output, output)

    with pytest.raises(GuardedCapsuleError, match="replay cache capacity"):
        capsule.execute(torch.ones(2, 3), request_id="bounded-second")
    assert capsule.versions == committed_versions
    assert torch.equal(capsule.module.weight, committed_weight)
    assert len(capsule._receipts) == 1
    assert first.request_id in capsule._receipts


def test_replay_byte_limit_fails_before_state_or_certificate_publication():
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"total": torch.zeros(())},
        body=mutating_body, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
        max_replay_output_bytes=15,  # mutating_body returns one 16-byte tensor
    )
    before_weight = capsule.module.weight.detach().clone()
    before_versions = capsule.versions

    with pytest.raises(GuardedCapsuleError, match="replay cache capacity"):
        capsule.execute(torch.ones(2, 3), request_id="too-large")

    assert capsule.versions == before_versions
    assert torch.equal(capsule.module.weight, before_weight)
    assert capsule._effect_signatures == {}
    assert capsule._receipts == {}
    assert capsule._replay_output_bytes == 0


def test_successful_commit_releases_only_the_inactive_slot_gradients():
    def gradient_body(module, state, x):
        del state
        module.zero_grad(set_to_none=True)
        loss = module(x).sum()
        loss.backward()
        with torch.no_grad():
            module.weight.add_(module.weight.grad, alpha=-0.01)
        return loss.detach()

    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={}, body=gradient_body,
        example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    capsule.execute(torch.ones(2, 3), request_id="gradient-first")
    active = capsule._active
    assert capsule._slots[active].weight.grad is not None
    assert capsule._slots[1 - active].weight.grad is None

    capsule.execute(torch.ones(2, 3), request_id="gradient-second")
    active = capsule._active
    assert capsule._slots[active].weight.grad is not None
    assert capsule._slots[1 - active].weight.grad is None


def test_identity_binds_initial_weights_and_runtime_configuration():
    first = TinyModule()
    second = TinyModule()
    with torch.no_grad():
        second.weight.add_(1)
    kwargs = dict(
        persistent_state={"total": torch.zeros(())}, body=mutating_body,
        example_inputs=(torch.ones(2, 3),), certified_no_external_effects=True,
    )
    first_capsule = GuardedSemanticCapsule(module=first, **kwargs)
    second_capsule = GuardedSemanticCapsule(module=second, **kwargs)
    assert first_capsule.program_digest != second_capsule.program_digest

    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = not old
        with pytest.raises(GuardedCapsuleError, match="runtime configuration changed"):
            first_capsule.execute(torch.ones(2, 3))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def test_full_request_identity_separates_offsets_but_effect_guard_can_reuse():
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"total": torch.zeros(())},
        body=mutating_body, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    backing = torch.ones(4, 3)
    _, first = capsule.execute(backing[:2], request_id="offset-zero")
    _, second = capsule.execute(backing[1:3], request_id="offset-one")
    assert first.guard_digest != second.guard_digest
    assert first.effect_guard_digest == second.effect_guard_digest
    assert len(capsule._effect_signatures) == 1


def test_changed_nested_effect_signature_refuses_mutable_capsule():
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"anchor": torch.zeros(())},
        body=data_dependent_trace, example_inputs=(torch.zeros(()),),
        certified_no_external_effects=True,
    )
    capsule.execute(torch.zeros(()), request_id="trace-zero")
    with pytest.raises(CapsuleEffectMismatch, match="nested-effect signature changed"):
        capsule.execute(torch.ones(()), request_id="trace-one")


def test_cached_write_fast_path_is_explicit_and_discards_write_escape():
    with pytest.raises(ExternalEffectsNotCertified, match="static tensor-control-flow"):
        GuardedSemanticCapsule(
            module=TinyModule(), persistent_state={"total": torch.zeros(())},
            body=planted_cached_write_escape,
            example_inputs=(torch.zeros(()),),
            certified_no_external_effects=True,
            enable_cached_write_fast_path=True,
        )

    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"total": torch.zeros(())},
        body=planted_cached_write_escape,
        example_inputs=(torch.zeros(()),),
        certified_no_external_effects=True,
        enable_cached_write_fast_path=True,
        certified_static_tensor_control_flow=True,
    )
    _, audit = capsule.execute(torch.zeros(()), request_id="cached-audit")
    assert audit.evidence_class == "OBSERVED_RUNTIME"
    before_weight = capsule.module.weight.detach().clone()
    before_versions = capsule.versions
    with pytest.raises(CapsuleEffectMismatch, match="lacks a schema write"):
        capsule.execute(torch.ones(()), request_id="cached-escape")
    assert torch.equal(capsule.module.weight, before_weight)
    assert capsule.versions == before_versions


def test_input_guard_and_rng_policy_fail_closed():
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={"total": torch.zeros(())},
        body=mutating_body, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True, allow_guard_variants=False,
    )
    with pytest.raises(CapsuleGuardMismatch):
        capsule.execute(torch.ones(3, 3))

    dropout = torch.nn.Dropout(0.5).train()

    def dropout_body(module, state, x):
        del state
        return module(x)

    rng_capsule = GuardedSemanticCapsule(
        module=dropout, persistent_state={"anchor": torch.zeros(())},
        body=dropout_body, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True, carry_rng=False,
    )
    with pytest.raises(CapsuleEffectMismatch, match="RNG policy"):
        rng_capsule.execute(torch.ones(2, 3))


def test_read_only_module_is_shared_only_after_validation_and_later_write_refuses():
    capsule = GuardedSemanticCapsule(
        module=TinyModule(), persistent_state={}, body=conditional_module_write,
        example_inputs=(torch.zeros(()),),
        certified_no_external_effects=True, expect_read_only_module=True,
    )
    before = capsule.module.weight.detach().clone()
    _, receipt = capsule.execute(torch.zeros(()), request_id="readonly-certify")
    assert capsule.module_slots_shared
    assert receipt.staged_module_bytes > 0
    with pytest.raises(CapsuleEffectMismatch, match="read-only shared module"):
        capsule.execute(torch.ones(()), request_id="readonly-plant")
    assert torch.equal(capsule.module.weight, before)


@pytest.mark.gpu
def test_dynamo_retains_lstm_and_native_dispatch_reaches_cudnn():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    torch.manual_seed(20260820)
    module = torch.nn.LSTM(8, 16, 2, dropout=0.0).to("cuda:0").eval()
    module.flatten_parameters()
    x = torch.randn(5, 3, 8, device="cuda:0")
    hidden = torch.zeros(2, 3, 16, device="cuda:0")
    cell = torch.zeros_like(hidden)
    compiled, report = capture_dynamo_region(
        module, (x, (hidden, cell)), allow_rnn=True,
    )
    assert any("lstm" in target for target in report.targets)
    assert "aten::_cudnn_rnn.default" in report.observed_operators
    with torch.no_grad():
        actual = compiled(x, (hidden, cell))[0]
        expected = module(x, (hidden, cell))[0]
    assert torch.equal(actual, expected)


@pytest.mark.gpu
def test_native_lstm_capsule_preserves_cudnn_and_commits_hidden_state():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    torch.manual_seed(20260821)
    module = torch.nn.LSTM(8, 16, 2, dropout=0.0).to("cuda:0").eval()
    reference = copy.deepcopy(module)
    module.flatten_parameters()
    reference.flatten_parameters()
    x = torch.randn(5, 3, 8, device="cuda:0")
    hidden = torch.zeros(2, 3, 16, device="cuda:0")
    cell = torch.zeros_like(hidden)
    with torch.no_grad():
        expected, (expected_h, expected_c) = reference(x, (hidden, cell))

    capsule = GuardedSemanticCapsule(
        module=module,
        persistent_state={"hidden": hidden, "cell": cell},
        body=lstm_forward_body, example_inputs=(x,),
        certified_no_external_effects=True, carry_rng=True,
        expect_read_only_module=True,
    )
    actual, receipt = capsule.execute(x, request_id="lstm-1")
    assert torch.equal(actual, expected)
    assert torch.equal(capsule.persistent_state["hidden"], expected_h)
    assert torch.equal(capsule.persistent_state["cell"], expected_c)
    operators = [item.operator for item in receipt.operations]
    assert "aten::_cudnn_rnn.default" in operators
    assert not any(
        item.operator.startswith("aten::set_") and item.authoritative_writes
        for item in receipt.operations
    )
    assert "state:hidden" in receipt.changed
    assert "state:cell" in receipt.changed
