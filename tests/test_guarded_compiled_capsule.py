"""Plants for the H-GSC2 static read-only fast path."""

from __future__ import annotations

import pytest
import torch

from djinn.server.guarded_compiled_capsule import (
    GuardedCompiledReadOnlyCapsule,
    StaticGraphCertificationError,
)
from djinn.server.guarded_semantic_capsule import (
    CapsuleGuardMismatch,
    ExternalEffectsNotCertified,
    GuardedCapsuleError,
)


class PureLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(6.0).reshape(2, 3))

    def forward(self, x):
        return x.mm(self.weight.t()).relu()


class MutatingLinear(PureLinear):
    def forward(self, x):
        with torch.no_grad():
            self.weight.add_(1)
        return super().forward(x)


class GraphBreakingLinear(PureLinear):
    def forward(self, x):
        if bool(x.sum().item()):
            return super().forward(x)
        return x[:, :2]


class ReturnsWeight(PureLinear):
    def forward(self, x):
        del x
        return self.weight.view_as(self.weight)


class StatefulDropout(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("anchor", torch.zeros(()))
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, x):
        return self.dropout(x) + self.anchor


def test_certification_is_explicit():
    with pytest.raises(ExternalEffectsNotCertified):
        GuardedCompiledReadOnlyCapsule(
            module=PureLinear(), example_inputs=(torch.ones(2, 3),),
        )


def test_static_graph_executes_replays_and_labels_evidence_honestly():
    module = PureLinear()
    expected = module(torch.ones(2, 3))
    capsule = GuardedCompiledReadOnlyCapsule(
        module=module, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    actual, receipt = capsule.execute(torch.ones(2, 3), request_id="static-1")
    assert torch.equal(actual, expected)
    assert receipt.evidence_class == "STATIC_GRAPH"
    assert receipt.staged_module_bytes == 0
    assert receipt.source_audit_effect_signature
    actual.add_(1000)
    replay, replay_receipt = capsule.execute(
        torch.ones(2, 3), request_id="static-1",
    )
    assert replay_receipt.replayed is True
    assert torch.equal(replay, expected)
    with pytest.raises(GuardedCapsuleError, match="different content"):
        capsule.execute(torch.zeros(2, 3), request_id="static-1")


def test_static_replay_cache_is_bounded_without_losing_existing_replay():
    capsule = GuardedCompiledReadOnlyCapsule(
        module=PureLinear(), example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True, max_replay_entries=1,
    )
    expected, _ = capsule.execute(torch.ones(2, 3), request_id="bounded-first")
    replay, receipt = capsule.execute(
        torch.ones(2, 3), request_id="bounded-first",
    )
    assert receipt.replayed is True
    assert torch.equal(replay, expected)

    with pytest.raises(GuardedCapsuleError, match="replay cache capacity"):
        capsule.execute(torch.ones(2, 3), request_id="bounded-second")
    assert len(capsule._receipts) == 1


def test_static_replay_byte_limit_refuses_result_retention():
    capsule = GuardedCompiledReadOnlyCapsule(
        module=PureLinear(), example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True, max_replay_output_bytes=15,
    )
    with pytest.raises(GuardedCapsuleError, match="replay cache capacity"):
        capsule.execute(torch.ones(2, 3), request_id="too-large")
    assert capsule._receipts == {}
    assert capsule._replay_output_bytes == 0


def test_mutating_graph_refuses_without_mutating_callers_module():
    module = MutatingLinear()
    before = module.weight.detach().clone()
    with pytest.raises(StaticGraphCertificationError, match="cold certification"):
        GuardedCompiledReadOnlyCapsule(
            module=module, example_inputs=(torch.ones(2, 3),),
            certified_no_external_effects=True,
        )
    assert torch.equal(module.weight, before)


def test_graph_break_refuses_full_graph_certification():
    with pytest.raises(StaticGraphCertificationError, match="cold certification"):
        GuardedCompiledReadOnlyCapsule(
            module=GraphBreakingLinear(), example_inputs=(torch.ones(2, 3),),
            certified_no_external_effects=True,
        )


def test_changed_input_guard_and_module_version_refuse():
    capsule = GuardedCompiledReadOnlyCapsule(
        module=PureLinear(), example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    with pytest.raises(CapsuleGuardMismatch, match="input guard"):
        capsule.execute(torch.ones(3, 3))
    with torch.no_grad():
        capsule.module.weight.add_(1)
    with pytest.raises(CapsuleGuardMismatch, match="module changed"):
        capsule.execute(torch.ones(2, 3))


def test_program_identity_is_stable_and_binds_weight_content():
    first = GuardedCompiledReadOnlyCapsule(
        module=PureLinear(), example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    second = GuardedCompiledReadOnlyCapsule(
        module=PureLinear(), example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    assert first.program_digest == second.program_digest
    changed = PureLinear()
    with torch.no_grad():
        changed.weight.add_(1)
    third = GuardedCompiledReadOnlyCapsule(
        module=changed, example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    assert first.program_digest != third.program_digest


def test_authoritative_alias_output_is_cloned_before_return():
    capsule = GuardedCompiledReadOnlyCapsule(
        module=ReturnsWeight(), example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    before = capsule.module.weight.detach().clone()
    output, _ = capsule.execute(torch.ones(2, 3))
    with torch.no_grad():
        output.add_(100)
    assert torch.equal(capsule.module.weight, before)


def test_runtime_policy_drift_and_uncarried_rng_refuse():
    capsule = GuardedCompiledReadOnlyCapsule(
        module=PureLinear(), example_inputs=(torch.ones(2, 3),),
        certified_no_external_effects=True,
    )
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = not old
        with pytest.raises(CapsuleGuardMismatch, match="runtime identity"):
            capsule.execute(torch.ones(2, 3))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old

    with pytest.raises(StaticGraphCertificationError, match="RNG policy"):
        GuardedCompiledReadOnlyCapsule(
            module=StatefulDropout().train(),
            example_inputs=(torch.ones(2, 3),),
            certified_no_external_effects=True, carry_rng=False,
        )
