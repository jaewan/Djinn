"""Plants for compiler-authorized selective R + 2D state."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

import djinn.server.compiler_selective_capsule as selective_module
from djinn.server.compiler_selective_capsule import (
    FunctionalCrossEntropy,
    CompilerSelectiveCapsule,
    FunctionalSGD,
    SelectiveCertificationError,
    SelectiveExecutionError,
    _ReadOnlyStorageBarrier,
    _mutation_targets,
    _storage_token,
)
from djinn.server.guarded_semantic_capsule import CapsuleGuardMismatch


TRUSTED_PREMISES = {
    "certified_no_external_effects": True,
    "certified_worker_owned_inputs": True,
}


class TinyFrozenBackbone(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Linear(4, 4)
        self.bn = torch.nn.BatchNorm1d(4)
        self.fc = torch.nn.Linear(4, 2)
        for parameter in (*self.backbone.parameters(), *self.bn.parameters()):
            parameter.requires_grad_(False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.relu(self.bn(self.backbone(value))))


def loss_fn(output, target):
    return torch.nn.functional.cross_entropy(output, target)


def _fixture(*, quota=1 << 20):
    torch.manual_seed(7)
    module = TinyFrozenBackbone().train()
    inputs = torch.randn(8, 4)
    target = torch.randint(0, 2, (8,))
    capsule = CompilerSelectiveCapsule(
        module=module, example_inputs=(inputs,), example_target=target,
        loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.01),
        max_replay_output_bytes=quota,
        **TRUSTED_PREMISES,
    )
    return module, inputs, target, capsule


def _native_step(module, inputs, target):
    output = module(inputs)
    loss = loss_fn(output, target)
    params = [module.fc.bias, module.fc.weight]
    gradients = torch.autograd.grad(loss, params)
    with torch.no_grad():
        for parameter, gradient in zip(params, gradients):
            parameter.copy_(parameter - 0.01 * gradient)
    return loss.detach()


def test_decomposed_signature_is_authority_and_matches_native_two_steps():
    module, inputs, target, capsule = _fixture()
    native = copy.deepcopy(module)
    raw = torch.export.export(copy.deepcopy(module), (inputs,), strict=True)
    assert _mutation_targets(raw.graph_signature, set(dict(module.named_buffers()))) == ()
    assert set(capsule.certificate.mutation_targets) == {
        "bn.running_mean", "bn.running_var", "bn.num_batches_tracked",
    }
    assert capsule.certificate.mutation_witness == "present"
    assert "bn.running_mean" in capsule._d_names
    assert "bn.running_mean" not in capsule._r_names

    for index in range(2):
        expected = _native_step(native, inputs, target)
        actual, receipt = capsule.execute(inputs, target=target, request_id=f"step-{index}")
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        snapshot = capsule.state_snapshot()
        for name, value in native.state_dict().items():
            torch.testing.assert_close(snapshot[name], value, rtol=1e-6, atol=1e-7)
        assert receipt.mode == (
            "COPY_ALL_PAIRED_CERTIFICATION" if index == 0 else "SELECTIVE_PAIRED_RAW"
        )


def test_registration_oracle_is_nonvacuous_and_restores_rng(monkeypatch):
    torch.manual_seed(11)
    module = TinyFrozenBackbone().train()
    inputs, target = torch.randn(8, 4), torch.randint(0, 2, (8,))
    rng_before = torch.get_rng_state().clone()
    original = CompilerSelectiveCapsule._run_paired_raw

    def planted_update(self, state, values, labels):
        loss, mutations, updates, output = original(self, state, values, labels)
        updates = dict(updates)
        updates["fc.weight"] = updates["fc.weight"] + 1
        return loss, mutations, updates, output

    monkeypatch.setattr(CompilerSelectiveCapsule, "_run_paired_raw", planted_update)
    with pytest.raises(SelectiveCertificationError, match="registration oracle"):
        CompilerSelectiveCapsule(
            module=module, example_inputs=(inputs,), example_target=target,
            loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.01),
            **TRUSTED_PREMISES,
        )
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_registration_refuses_consistently_omitted_hidden_bn_mutation(monkeypatch):
    torch.manual_seed(13)
    module = TinyFrozenBackbone().train()
    inputs, target = torch.randn(8, 4), torch.randint(0, 2, (8,))
    original = selective_module._mutation_targets

    def omit_running_mean(signature, buffers):
        return tuple(
            name for name in original(signature, buffers)
            if name != "bn.running_mean"
        )

    monkeypatch.setattr(selective_module, "_mutation_targets", omit_running_mean)
    with pytest.raises(SelectiveCertificationError, match="uncertified R storage"):
        CompilerSelectiveCapsule(
            module=module, example_inputs=(inputs,), example_target=target,
            loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.01),
            **TRUSTED_PREMISES,
        )


def test_compaction_is_exactly_r_plus_two_d_and_never_writes_r():
    _, inputs, target, capsule = _fixture()
    capsule.execute(inputs, target=target, request_id="first")
    before = {
        name: (value.detach().clone(), _storage_token(value))
        for name, value in capsule._r_state.items()
    }
    capsule.execute(inputs, target=target, request_id="second")
    for name, (value, token) in before.items():
        assert _storage_token(capsule._r_state[name]) == token
        assert torch.equal(capsule._r_state[name], value)
    accounting = capsule.physical_accounting()
    assert accounting["physical_state_bytes"] == accounting["expected_compact_bytes"]
    assert accounting["physical_state_bytes"] == (
        accounting["R_bytes"] + 2 * accounting["D_bytes"]
    )


def test_retry_replays_but_changed_request_conflicts():
    _, inputs, target, capsule = _fixture()
    output, receipt = capsule.execute(inputs, target=target, request_id="same")
    receipt.versions_before["fc.weight"] = 999
    receipt.versions_after["fc.weight"] = 999
    replayed, replay = capsule.execute(inputs, target=target, request_id="same")
    assert replay.replayed and replay.versions_after["fc.weight"] == 1
    assert torch.equal(output, replayed)
    with pytest.raises(SelectiveExecutionError, match="identity conflict"):
        capsule.execute(inputs + 1, target=target, request_id="same")
    for invalid in ("", 1, True):
        with pytest.raises(ValueError, match="request_id"):
            capsule.execute(inputs, target=target, request_id=invalid)  # type: ignore[arg-type]


def test_guard_target_and_output_quota_fail_before_publication():
    _, inputs, target, capsule = _fixture(quota=0)
    before, versions = capsule.state_snapshot(), capsule.versions
    with pytest.raises(SelectiveExecutionError, match="quota"):
        capsule.execute(inputs, target=target, request_id="quota")
    assert capsule.versions == versions and capsule._certified_published is False
    for name, value in before.items():
        assert torch.equal(capsule.state_snapshot()[name], value)
    with pytest.raises(CapsuleGuardMismatch):
        capsule.execute(inputs, target=target.to(torch.int32), request_id="target")
    class TensorSubclass(torch.Tensor):
        pass

    subclass_input = torch.Tensor._make_subclass(TensorSubclass, inputs, False)
    with pytest.raises(SelectiveCertificationError, match="plain Tensor"):
        capsule.execute(subclass_input, target=target, request_id="subclass")


def test_certificate_mutation_and_physical_replacement_are_refused_preexecution():
    _, inputs, target, capsule = _fixture()
    versions = capsule.versions
    capsule._certificate = replace(
        capsule.certificate, mutation_targets=capsule.certificate.mutation_targets[:-1]
    )
    with pytest.raises(SelectiveCertificationError, match="certificate content"):
        capsule.execute(inputs, target=target, request_id="tamper")
    assert capsule.versions == versions

    _, inputs, target, capsule = _fixture()
    capsule._full_slots[capsule._active]["fc.weight"] = (
        capsule._full_slots[capsule._active]["fc.weight"].clone().requires_grad_()
    )
    with pytest.raises(SelectiveCertificationError, match="storage identity"):
        capsule.execute(inputs, target=target, request_id="replace")

    _, inputs, target, capsule = _fixture()
    capsule._graph_module = torch.fx.symbolic_trace(lambda value: value)
    with pytest.raises(SelectiveCertificationError, match="graph"):
        capsule.execute(inputs, target=target, request_id="graph-replacement")


def test_paired_authority_lineage_and_r_write_barrier_refuse_preoperation():
    _, inputs, target, capsule = _fixture()
    capsule.execute(inputs, target=target, request_id="compact")
    before = capsule.state_snapshot()

    capsule._authority_signature = capsule._signature
    with pytest.raises(SelectiveCertificationError, match="authority signature"):
        capsule.execute(inputs, target=target, request_id="missing-bn-authority")
    after = capsule.state_snapshot()
    for name in before:
        assert torch.equal(before[name], after[name])

    _, inputs, target, capsule = _fixture()
    capsule._lineage_token = "separately-exported-program"
    with pytest.raises(SelectiveCertificationError, match="lineage"):
        capsule.execute(inputs, target=target, request_id="wrong-lineage")

    frozen = torch.ones(4)
    token = (str(frozen.device), _storage_token(frozen))
    with pytest.raises(SelectiveCertificationError, match="write to protected storage"):
        with _ReadOnlyStorageBarrier({token}):
            frozen.add_(1)
    assert torch.equal(frozen, torch.ones(4))


def test_raw_mutation_targets_are_private_d_after_compaction():
    _, inputs, target, capsule = _fixture()
    capsule.execute(inputs, target=target, request_id="compact")
    assert capsule._r_state is not None and capsule._d_slots is not None
    for name in capsule.certificate.mutation_targets:
        assert name not in capsule._r_state
        first = capsule._d_slots[0][name]
        second = capsule._d_slots[1][name]
        assert _storage_token(first) != _storage_token(second)


def test_raw_storage_rebind_refuses_and_rebuilds_inactive_slot(monkeypatch):
    _, inputs, target, capsule = _fixture()
    capsule.execute(inputs, target=target, request_id="compact")
    before, versions = capsule.state_snapshot(), capsule.versions
    original = capsule._run_paired_raw

    def planted_rebind(state, values, labels):
        result = original(state, values, labels)
        read_only = state["backbone.weight"]
        victim = state["fc.weight"]
        with torch.no_grad():
            victim.set_(
                read_only.untyped_storage(), 0, victim.shape, victim.stride(),
            )
        return result

    monkeypatch.setattr(capsule, "_run_paired_raw", planted_rebind)
    with pytest.raises(SelectiveCertificationError, match="topology|aliases physical R"):
        capsule.execute(inputs, target=target, request_id="rebind")
    assert capsule.versions == versions
    for name, value in before.items():
        assert torch.equal(capsule.state_snapshot()[name], value)
    # Failure recovery reconstructs a private inactive D rather than leaving a
    # poisoned storage binding for the next copy.
    assert capsule._d_slots is not None
    assert _storage_token(capsule._d_slots[0]["fc.weight"]) != _storage_token(
        capsule._d_slots[1]["fc.weight"]
    )


def test_fresh_same_layout_storage_rebind_refuses_before_publication(monkeypatch):
    _, inputs, target, capsule = _fixture()
    capsule.execute(inputs, target=target, request_id="compact")
    before, versions = capsule.state_snapshot(), capsule.versions
    original = capsule._run_paired_raw

    def planted_fresh_rebind(state, values, labels):
        result = original(state, values, labels)
        victim = state["fc.weight"]
        replacement = torch.empty_like(victim)
        with torch.no_grad():
            victim.set_(
                replacement.untyped_storage(), 0, victim.shape, victim.stride(),
            )
        return result

    monkeypatch.setattr(capsule, "_run_paired_raw", planted_fresh_rebind)
    with pytest.raises(SelectiveCertificationError, match="physical storage identity"):
        capsule.execute(inputs, target=target, request_id="fresh-rebind")
    assert capsule.versions == versions
    for name, value in before.items():
        assert torch.equal(capsule.state_snapshot()[name], value)
    assert capsule._d_slots is not None
    assert _storage_token(capsule._d_slots[0]["fc.weight"]) != _storage_token(
        capsule._d_slots[1]["fc.weight"]
    )


def test_external_module_changes_do_not_reach_unbound_execution():
    module, inputs, target, capsule = _fixture()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(1000)
    module.eval()
    output, _ = capsule.execute(inputs, target=target, request_id="owned")
    assert torch.isfinite(output)


def test_registered_policy_code_monkeypatch_refuses_before_execution(monkeypatch):
    _, inputs, target, capsule = _fixture()
    versions = capsule.versions

    def planted_apply(self, parameter, gradient):
        return parameter - self.learning_rate * gradient + 1

    monkeypatch.setattr(FunctionalSGD, "apply", planted_apply)
    with pytest.raises(SelectiveCertificationError, match="optimizer implementation"):
        capsule.execute(inputs, target=target, request_id="patched-optimizer")
    assert capsule.versions == versions


def test_registered_loss_code_and_paired_lifted_correspondence_are_live(monkeypatch):
    _, inputs, target, capsule = _fixture()

    def planted_loss(self, output, labels):
        return torch.nn.functional.cross_entropy(output, labels) + 1

    monkeypatch.setattr(FunctionalCrossEntropy, "__call__", planted_loss)
    with pytest.raises(SelectiveCertificationError, match="loss implementation"):
        capsule.execute(inputs, target=target, request_id="patched-loss")

    monkeypatch.undo()
    _, inputs, target, capsule = _fixture()
    bad = copy.deepcopy(capsule._authority_signature)
    bad.input_specs[0] = replace(bad.input_specs[0], target="wrong.weight")
    capsule._authority_signature = bad
    with pytest.raises(SelectiveCertificationError, match="lifted parameter-buffer"):
        capsule.execute(inputs, target=target, request_id="wrong-lifted-state")


def test_unsupported_state_and_ambiguous_tied_updates_refuse():
    assert FunctionalSGD(0.1)
    with pytest.raises(ValueError):
        FunctionalSGD(True)

    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.one = torch.nn.Parameter(torch.ones(4, 4))
            self.two = torch.nn.Parameter(self.one.data)
            self.register_buffer("counter", torch.zeros(()))

        def forward(self, value):
            self.counter.add_(1)
            return value @ self.one + value @ self.two

    value = torch.ones(2, 4)
    with pytest.raises(
        SelectiveCertificationError,
        match="alias topology|multiple direct updates",
    ):
        CompilerSelectiveCapsule(
            module=Tied(), example_inputs=(value,),
            example_target=torch.zeros(2, dtype=torch.long),
            loss_fn=FunctionalCrossEntropy(),
            optimizer=FunctionalSGD(0.1),
            **TRUSTED_PREMISES,
        )


def test_seeded_graph_and_nonfunctional_graph_nodes_are_refused():
    class DropoutModel(TinyFrozenBackbone):
        def forward(self, value):
            return self.fc(torch.dropout(self.bn(self.backbone(value)), 0.5, True))

    torch.manual_seed(1)
    module = DropoutModel().train()
    inputs, target = torch.randn(8, 4), torch.randint(0, 2, (8,))
    with pytest.raises(SelectiveCertificationError, match="seeded"):
        CompilerSelectiveCapsule(
            module=module, example_inputs=(inputs,), example_target=target,
            loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.1),
            **TRUSTED_PREMISES,
        )


def test_arbitrary_loss_and_output_alias_capability_are_refused():
    module, inputs, target, _ = _fixture()
    for field, value in (
        ("certified_no_external_effects", False),
        ("certified_no_external_effects", 1),
        ("certified_worker_owned_inputs", False),
        ("certified_worker_owned_inputs", 1),
    ):
        premises = dict(TRUSTED_PREMISES)
        premises[field] = value
        with pytest.raises(SelectiveCertificationError, match="trusted premise"):
            CompilerSelectiveCapsule(
                module=module, example_inputs=(inputs,), example_target=target,
                loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.1),
                **premises,
            )
    with pytest.raises(SelectiveCertificationError, match="registered FunctionalCrossEntropy"):
        CompilerSelectiveCapsule(
            module=module, example_inputs=(inputs,), example_target=target,
            loss_fn=lambda output, labels: loss_fn(output, labels),  # type: ignore[arg-type]
            optimizer=FunctionalSGD(0.1),
            **TRUSTED_PREMISES,
        )

    class SpoofedLoss(FunctionalCrossEntropy):
        def __call__(self, output, target):
            output.add_(100)
            return super().__call__(output, target)

    class SpoofedOptimizer(FunctionalSGD):
        def apply(self, parameter, gradient):
            parameter.add_(100)
            return super().apply(parameter, gradient)

    with pytest.raises(SelectiveCertificationError, match="registered FunctionalCrossEntropy"):
        CompilerSelectiveCapsule(
            module=module, example_inputs=(inputs,), example_target=target,
            loss_fn=SpoofedLoss(), optimizer=FunctionalSGD(0.1),
            **TRUSTED_PREMISES,
        )
    with pytest.raises(SelectiveCertificationError, match="registered FunctionalSGD"):
        CompilerSelectiveCapsule(
            module=module, example_inputs=(inputs,), example_target=target,
            loss_fn=FunctionalCrossEntropy(), optimizer=SpoofedOptimizer(0.1),
            **TRUSTED_PREMISES,
        )

    class AliasedOutput(TinyFrozenBackbone):
        def __init__(self):
            super().__init__()
            self.register_buffer("frozen", torch.arange(4.0))

        def forward(self, value):
            logits = super().forward(value)
            return logits, self.frozen.view(2, 2)

    aliased = AliasedOutput().train()
    frozen_before = aliased.frozen.clone()
    with pytest.raises(SelectiveCertificationError, match="output aliases"):
        CompilerSelectiveCapsule(
            module=aliased, example_inputs=(inputs,), example_target=target,
            loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.1),
            **TRUSTED_PREMISES,
        )
    assert torch.equal(aliased.frozen, frozen_before)


class _JustLinear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 2)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.fc(value)


class TinyFrozenLayerNormHead(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Linear(4, 4)
        self.ln = torch.nn.LayerNorm(4)
        self.fc = torch.nn.Linear(4, 2)
        for parameter in (*self.backbone.parameters(), *self.ln.parameters()):
            parameter.requires_grad_(False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.relu(self.ln(self.backbone(value))))


def test_eval_tiny_admits_absent_mutation_witness_and_keeps_bn_in_r():
    torch.manual_seed(21)
    module = TinyFrozenBackbone().eval()
    inputs, target = torch.randn(8, 4), torch.randint(0, 2, (8,))
    capsule = CompilerSelectiveCapsule(
        module=copy.deepcopy(module), example_inputs=(inputs,), example_target=target,
        loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.01),
        **TRUSTED_PREMISES,
    )
    assert capsule.certificate.mutation_witness == "absent"
    assert capsule.certificate.mutation_targets == ()
    assert set(capsule._d_names) == {"fc.bias", "fc.weight"}
    assert "bn.running_mean" in capsule._r_names
    before = {
        name: capsule.state_snapshot()[name].clone()
        for name in ("bn.running_mean", "bn.running_var", "bn.num_batches_tracked")
    }
    native = copy.deepcopy(module).eval()
    expected = _native_step(native, inputs, target)
    actual, _receipt = capsule.execute(inputs, target=target, request_id="eval-step")
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    snapshot = capsule.state_snapshot()
    for name, value in before.items():
        assert torch.equal(snapshot[name], value)


def test_linear_only_and_layernorm_head_admit_absent_witness():
    torch.manual_seed(22)
    inputs, target = torch.randn(8, 4), torch.randint(0, 2, (8,))
    linear = CompilerSelectiveCapsule(
        module=_JustLinear().train(), example_inputs=(inputs,), example_target=target,
        loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.01),
        **TRUSTED_PREMISES,
    )
    assert linear.certificate.mutation_witness == "absent"
    assert set(linear._d_names) == {"fc.bias", "fc.weight"}
    assert linear._r_names == set()
    loss, _receipt = linear.execute(inputs, target=target, request_id="linear-step")
    assert torch.isfinite(loss)

    head = CompilerSelectiveCapsule(
        module=TinyFrozenLayerNormHead().train(),
        example_inputs=(inputs,), example_target=target,
        loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.01),
        **TRUSTED_PREMISES,
    )
    assert head.certificate.mutation_witness == "absent"
    assert "ln.weight" in head._r_names
    assert "fc.weight" in head._d_names
    assert "ln.weight" not in head._d_names
    loss, _receipt = head.execute(inputs, target=target, request_id="ln-step")
    assert torch.isfinite(loss)


def test_empty_mutation_extractor_on_train_tiny_still_refuses_at_oracle(monkeypatch):
    torch.manual_seed(23)
    module = TinyFrozenBackbone().train()
    inputs, target = torch.randn(8, 4), torch.randint(0, 2, (8,))

    def omit_all(signature, buffers):
        del signature, buffers
        return ()

    monkeypatch.setattr(selective_module, "_mutation_targets", omit_all)
    with pytest.raises(
        SelectiveCertificationError,
        match="uncertified R storage|write to protected storage",
    ):
        CompilerSelectiveCapsule(
            module=module, example_inputs=(inputs,), example_target=target,
            loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.01),
            **TRUSTED_PREMISES,
        )
