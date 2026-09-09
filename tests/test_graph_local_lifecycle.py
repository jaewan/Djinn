import pytest
import torch

from djinn.optimizations.graph_local_lifecycle import (
    BoundedLifecycleExecutor,
    LifecycleSafetyError,
    build_lifecycle_plan,
)


class PureLocalGraph(torch.nn.Module):
    def forward(self, value):
        first = torch.sin(value)
        first_summary = first.sum(dim=1)
        second = torch.cos(value)
        second_summary = second.sum(dim=1)
        return first_summary + second_summary


class ViewGraph(torch.nn.Module):
    def forward(self, value):
        return value.view(-1)


class MutatingGraph(torch.nn.Module):
    def forward(self, value):
        value.add_(1)
        return value


class OmittedAtenGraph(torch.nn.Module):
    def forward(self, value):
        return torch.relu(value)


class PythonRetentionGraph(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.retained = []

    def forward(self, value):
        self.retained.append(value)
        return torch.sin(value)


def _static_plan(module, args):
    exported = torch.export.export(module, args, strict=True)
    return build_lifecycle_plan(
        exported,
        args,
        graph_module=exported.module(),
    )


def test_static_inspector_proves_last_consumers_but_public_executor_is_disabled():
    value = torch.randn(4, 8)
    plan, reason = _static_plan(PureLocalGraph(), (value,))

    assert reason is None
    assert plan is not None
    by_overload = {proof.overload: proof for proof in plan.node_proofs}
    assert by_overload["aten.sin.default"].last_consumer.startswith("sum")
    assert by_overload["aten.cos.default"].last_consumer.startswith("sum")

    executor = BoundedLifecycleExecutor.prepare(PureLocalGraph(), (value,))
    assert executor.plan is None
    assert executor.rejection_reason == "python_effects_unprovable"


def test_public_executor_falls_back_exactly_without_managed_execution():
    value = torch.randn(4, 8)
    module = PureLocalGraph()
    result = BoundedLifecycleExecutor.prepare(module, (value,)).run(value)

    assert result.receipt.managed is False
    assert result.receipt.fallback_reason == "python_effects_unprovable"
    assert result.receipt.bytes_allocator_reclaimed == 0
    assert result.receipt.bytes_allocator_reused == 0
    assert torch.equal(result.output, module(value))


def test_direct_managed_construction_is_refused():
    value = torch.randn(4, 8)
    module = PureLocalGraph()
    exported = torch.export.export(module, (value,), strict=True)
    graph_module = exported.module()
    plan, reason = build_lifecycle_plan(
        exported,
        (value,),
        graph_module=graph_module,
    )

    assert plan is not None
    assert reason is None
    with pytest.raises(LifecycleSafetyError, match="managed lifecycle construction is disabled"):
        BoundedLifecycleExecutor(
            module,
            exported,
            graph_module,
            plan,
            None,
            (),
        )


def test_python_retention_is_rejected_before_export_can_mutate_the_list():
    value = torch.randn(4, 8)
    module = PythonRetentionGraph()

    executor = BoundedLifecycleExecutor.prepare(module, (value,))

    assert executor.rejection_reason == "python_effects_unprovable"
    assert module.retained == []
    result = executor.run(value)
    assert result.receipt.managed is False
    assert module.retained == [value]
    assert torch.equal(result.output, torch.sin(value))


def test_view_alias_is_unknown_to_static_inspector():
    value = torch.randn(4, 8)
    plan, reason = _static_plan(ViewGraph(), (value,))

    assert plan is None
    assert reason == "operation_not_allowlisted:aten.view.default"


def test_mutation_is_unknown_and_classification_does_not_mutate_input():
    value = torch.randn(4, 8)
    original = value.clone()
    executor = BoundedLifecycleExecutor.prepare(MutatingGraph(), (value,))

    assert executor.rejection_reason == "python_effects_unprovable"
    assert torch.equal(value, original)


def test_omitted_aten_operation_is_unknown_to_static_inspector():
    value = torch.randn(4, 8)
    plan, reason = _static_plan(OmittedAtenGraph(), (value,))

    assert plan is None
    assert reason == "operation_not_allowlisted:aten.relu.default"


@pytest.mark.gpu
def test_cuda_public_executor_is_inactive_and_exact():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    value = torch.randn(1024, 1024, device="cuda")
    module = PureLocalGraph().cuda().eval()
    executor = BoundedLifecycleExecutor.prepare(module, (value,))

    with torch.no_grad():
        reference = module(value)
        result = executor.run(value)
    torch.cuda.synchronize()

    assert result.receipt.managed is False
    assert result.receipt.fallback_reason == "python_effects_unprovable"
    assert result.receipt.bytes_allocator_reclaimed == 0
    assert result.receipt.bytes_allocator_reused == 0
    assert torch.equal(result.output, reference)
