"""Exact operator identity on the wire, and which routes it governs.

The identity collapse was not one bug in one place. `aten::add.Tensor` became
`aten::add` at capture, and every layer downstream inherited the loss, so
strict-mode admission over exact overloads could not admit anything. The repair
keeps the legacy operation name for routing and display and carries exact
identity beside it in its own field.

These tests pin the repair and, just as importantly, pin the **route partition**:
admission governs the per-operator subgraph route, and does not govern the
registered-model route, which runs a whole `nn.Module` forward in native PyTorch
on the worker. A capability check in one executor is not coverage of the system,
and the difference has to be stated rather than assumed.
"""

from __future__ import annotations

import json

import pytest
import torch

from djinn.frontend.core import execution_mode as em
from djinn.frontend.core import operator_identity as oi
from djinn.frontend.core.capability_manifest import CapabilityLevel, build_manifest
from djinn.frontend.core.universal_dispatcher import get_universal_dispatcher
from djinn.server.subgraph_executor import SubgraphExecutor

ADD_TENSOR_SCHEMA = (
    "aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor"
)


@pytest.fixture(autouse=True)
def _clean_policy():
    em._worker_policy = None
    yield
    em._worker_policy = None


def _identity_payload(**overrides):
    payload = {
        "namespace": "aten",
        "name": "add",
        "overload": "Tensor",
        "schema": ADD_TENSOR_SCHEMA,
        "schema_digest": oi.schema_hash(ADD_TENSOR_SCHEMA),
    }
    payload.update(overrides)
    return payload


# 1. exact identity survives capture and round-trip
def test_identity_from_a_real_op_overload_is_exact():
    identity = oi.identity_from_callable(torch.ops.aten.add.Tensor)
    assert identity.qualified_name == "aten::add.Tensor"
    assert identity.schema_digest == oi.schema_hash(str(torch.ops.aten.add.Tensor._schema))
    round_tripped = oi.OperatorIdentity.from_dict(json.loads(json.dumps(identity.to_dict())))
    assert round_tripped == identity


# 2. overloads are not interchangeable
def test_add_scalar_is_not_interchangeable_with_add_tensor():
    tensor_overload = oi.identity_from_callable(torch.ops.aten.add.Tensor)
    scalar_overload = oi.identity_from_callable(torch.ops.aten.add.Scalar)
    assert tensor_overload.qualified_name != scalar_overload.qualified_name
    assert tensor_overload.schema_digest != scalar_overload.schema_digest

    manifest = build_manifest(application_certified=["aten::add.Tensor"])
    assert manifest.admits("aten::add.Tensor", CapabilityLevel.APPLICATION_CERTIFIED)
    assert not manifest.admits("aten::add.Scalar", CapabilityLevel.APPLICATION_CERTIFIED)


def test_capture_identity_is_consumed_not_reused():
    """A stale identity must never be adopted by a later, different operation."""
    oi.record_capture_identity("aten::add", oi.identity_from_callable(torch.ops.aten.add.Tensor))
    assert oi.consume_capture_identity("aten::add") is not None
    assert oi.consume_capture_identity("aten::add") is None, "identity was reused"

    oi.record_capture_identity("aten::add", oi.identity_from_callable(torch.ops.aten.add.Tensor))
    assert oi.consume_capture_identity("aten::mul") is None, (
        "an identity recorded for add was adopted by mul"
    )


# 3 and 4. admission over exact identity
def test_certified_exact_overload_is_admitted_and_uncertified_is_refused():
    dispatcher = get_universal_dispatcher()
    x = torch.randn(2, 2)
    manifest = build_manifest(application_certified=["aten::add.Tensor"])
    with em.strict_mode(manifest=manifest, level=CapabilityLevel.APPLICATION_CERTIFIED):
        assert dispatcher.dispatch("aten::add.Tensor", [x, x], {}).shape == (2, 2)
        with pytest.raises(em.OperatorNotAdmittedError):
            dispatcher.dispatch("aten::mul.Tensor", [x, x], {})


# 5. missing identity is refused in strict mode, with a distinct error
def test_missing_identity_is_refused_in_strict_mode_only():
    dispatcher = get_universal_dispatcher()
    x = torch.randn(2, 2)
    manifest = build_manifest(application_certified=["aten::add.Tensor"])

    with em.strict_mode(manifest=manifest, level=CapabilityLevel.APPLICATION_CERTIFIED):
        with pytest.raises(em.MissingOperatorIdentityError):
            dispatcher.dispatch("aten::add", [x, x], {})

    # Broad mode accepts the legacy form, which is the documented compatibility policy.
    assert dispatcher.dispatch("aten::add", [x, x], {}).shape == (2, 2)


def test_the_three_refusal_reasons_are_distinct_types():
    """Missing identity, unvalidated operator, and nonexistent operator are
    different failures and must not be reported as one."""
    assert em.MissingOperatorIdentityError is not em.OperatorNotAdmittedError
    assert not issubclass(em.MissingOperatorIdentityError, oi.UnsupportedOperatorError)
    assert not issubclass(em.OperatorNotAdmittedError, oi.UnsupportedOperatorError)


# 6 and 7. wire-level verification before invocation
def test_packet_name_and_identity_mismatch_is_refused_before_invocation():
    executor = SubgraphExecutor(gpu_id=0)
    with pytest.raises(RuntimeError, match="disagrees with the legacy operation name"):
        executor._authoritative_operation(
            {"operator_identity": _identity_payload(name="mul")}, "aten::add"
        )


def test_schema_digest_tampering_is_refused_before_invocation():
    executor = SubgraphExecutor(gpu_id=0)
    with pytest.raises(RuntimeError, match="schema digest does not match"):
        executor._authoritative_operation(
            {"operator_identity": _identity_payload(schema_digest="0" * 16)}, "aten::add"
        )


def test_exact_identity_overrides_the_legacy_name():
    executor = SubgraphExecutor(gpu_id=0)
    assert executor._authoritative_operation(
        {"operator_identity": _identity_payload()}, "aten::add"
    ) == "aten::add.Tensor"
    assert executor._authoritative_operation({}, "aten::add") == "aten::add"


def test_builder_emits_the_identity_field():
    import inspect

    from djinn.frontend.graph import subgraph_builder

    source = inspect.getsource(subgraph_builder)
    assert "'operator_identity'" in source, (
        "the serialized op spec no longer carries exact identity; strict-mode "
        "admission would silently fall back to the collapsed packet name"
    )


# 9. admitted operators keep catch compatibility and diagnostic
def test_an_admitted_overloads_exception_keeps_type_and_diagnostic():
    dispatcher = get_universal_dispatcher()
    manifest = build_manifest(application_certified=["aten::add.Tensor"])
    with em.strict_mode(manifest=manifest, level=CapabilityLevel.APPLICATION_CERTIFIED):
        with pytest.raises(RuntimeError) as excinfo:
            dispatcher.dispatch("aten::add.Tensor", [torch.randn(3, 4), torch.randn(5, 6)], {})
    assert not isinstance(excinfo.value, em.OperatorNotAdmittedError)
    assert "must match" in str(excinfo.value)


# --------------------------------------------------------------------------
# Route coverage audit
# --------------------------------------------------------------------------

def test_route_coverage_partition_is_explicit():
    """Which worker routes pass through capability admission, and which do not.

    Recorded as a test so the partition cannot drift silently. Admission is a
    *per-captured-operator* mechanism, so it governs the subgraph/materialization
    route. The registered-model route executes a whole `nn.Module` forward in
    native PyTorch on the worker and never enters Djinn's dispatcher, so operator
    admission is inapplicable there -- that route is governed by model identity
    and pinning instead. Activation hooks and the persistent-state store likewise
    do not dispatch captured operators.

    The consequence for the paper: the declared-subset claim must be stated per
    route. Strict-mode operator admission is not a system-wide guarantee.
    """
    import inspect

    from djinn.server import activation_hooks, hybrid_executor, persistent_state_store
    from djinn.server import subgraph_executor as subgraph_module

    covered = inspect.getsource(subgraph_module)
    assert "universal_dispatcher.dispatch" in covered, (
        "the subgraph route no longer dispatches through the admission point"
    )

    for module, name in (
        (hybrid_executor, "registered-model execution"),
        (activation_hooks, "activation capture/patching"),
        (persistent_state_store, "persistent state"),
    ):
        source = inspect.getsource(module)
        assert "universal_dispatcher" not in source, (
            f"{name} now dispatches captured operators. It has become subject to "
            "capability admission, which changes the route partition documented "
            "in ASPLOS_PAPER_SKELETON.md A1.2c -- update it deliberately."
        )

    # And the model route really does run a native module forward.
    assert "gpu_model(**gpu_inputs)" in inspect.getsource(hybrid_executor)
