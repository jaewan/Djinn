"""Exact dispatch: resolve once, invoke once, propagate.

The defect these tests pin: the worker received a collapsed operator name such
as `aten::add` and tried `torch.ops.aten.add`, then `torch.add`, then
`tensor.add()`, each wrapped in `except Exception`. A genuine shape or dtype
error raised by the correct ATen operator was swallowed as evidence that the
namespace was wrong, and the caller was told the operator might not exist.

The repair separates resolution from invocation. Only lookup failures raise
`UnsupportedOperatorError`; once an operator resolves it is invoked exactly once
and its own exception propagates. Nothing is caught after invocation -- catching
`TypeError` would recreate the same defect, because a resolved PyTorch operator
raises `TypeError` for genuine argument errors.
"""

from __future__ import annotations

import pytest
import torch

from djinn.frontend.core import operator_identity as oi
from djinn.frontend.core.universal_dispatcher import get_universal_dispatcher


@pytest.fixture()
def dispatcher():
    return get_universal_dispatcher()


# --------------------------------------------------------------------------
# Identity is preserved, not collapsed
# --------------------------------------------------------------------------

def test_capture_preserves_the_exact_overload():
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = []

    class Capture(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(func)
            return func(*args, **(kwargs or {}))

    with Capture():
        x = torch.randn(4, 4)
        x.view(16)
        x + x
        x.transpose(0, 1)

    names = {
        oi.identity_from_callable(f).qualified_name
        for f in seen
        if oi.identity_from_callable(f) is not None
    }
    assert "aten::view.default" in names
    assert "aten::add.Tensor" in names
    assert "aten::transpose.int" in names, (
        "Overload names were collapsed. `aten::add.Tensor` and `aten::add.Scalar` "
        "have different schemas; losing the overload is what made the worker guess."
    )


def test_parse_accepts_exact_and_legacy_forms():
    exact = oi.parse_qualified_name("aten::view.default")
    assert (exact.namespace, exact.name, exact.overload) == ("aten", "view", "default")

    legacy = oi.parse_qualified_name("aten::view")
    assert legacy.overload is None, (
        "A legacy collapsed name must resolve to the operator packet so PyTorch "
        "performs its own overload resolution -- not to a guessed overload."
    )


def test_schema_digest_mismatch_is_a_resolution_failure():
    ident = oi.OperatorIdentity(
        namespace="aten", name="view", overload="default", schema_digest="0" * 16
    )
    with pytest.raises(oi.UnsupportedOperatorError):
        oi.resolve(ident)


def test_missing_named_overload_never_weakens_to_packet():
    ident = oi.OperatorIdentity(
        namespace="aten", name="add", overload="djinn_missing_overload",
    )
    with pytest.raises(oi.UnsupportedOperatorError, match="exact overload is absent"):
        oi.resolve(ident)


# --------------------------------------------------------------------------
# The repaired behavior
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "operation,inputs",
    [
        ("aten::add", [torch.randn(3, 4), torch.randn(5, 6)]),
        ("aten::matmul", [torch.randn(2, 3), torch.randn(4, 5)]),
        ("aten::div", [torch.randn(3, 4), torch.randn(5, 5)]),
    ],
)
def test_shape_errors_propagate_as_the_operator_raised_them(dispatcher, operation, inputs):
    with pytest.raises(RuntimeError) as excinfo:
        dispatcher.dispatch(operation, inputs, {})
    assert not isinstance(excinfo.value, oi.UnsupportedOperatorError), (
        "A shape error was reported as an unresolvable operator again."
    )
    assert "must match" in str(excinfo.value) or "cannot be multiplied" in str(excinfo.value), (
        "The operator's diagnostic was lost. The whole point of the repair is that "
        "the caller learns what was actually wrong."
    )


def test_dtype_error_propagates_with_its_diagnostic(dispatcher):
    a = torch.randn(2, 2)
    b = torch.randn(2, 2).to(torch.float64)
    with pytest.raises(RuntimeError) as excinfo:
        dispatcher.dispatch("aten::mm", [a, b], {})
    assert "dtype" in str(excinfo.value).lower()


def test_unresolvable_operator_fails_closed(dispatcher):
    with pytest.raises(oi.UnsupportedOperatorError):
        dispatcher.dispatch("aten::djinn_definitely_not_an_operator", [torch.randn(2, 2)], {})


def test_no_fallback_after_a_successful_resolution(monkeypatch, dispatcher):
    """If a resolved operator raises, no other namespace may be tried."""
    calls = []
    real_invoke = oi.invoke

    def counting_invoke(resolved, args, kwargs):
        calls.append(resolved)
        return real_invoke(resolved, args, kwargs)

    monkeypatch.setattr(
        "djinn.frontend.core.universal_dispatcher.invoke", counting_invoke
    )
    with pytest.raises(RuntimeError):
        dispatcher.dispatch("aten::add", [torch.randn(3, 4), torch.randn(5, 6)], {})
    assert len(calls) == 1, f"operator was invoked {len(calls)} times; must be exactly once"


def test_native_not_implemented_error_does_not_enter_manual_executor_fallback(monkeypatch):
    from djinn.server.executor import SimpleExecutor

    executor = SimpleExecutor()

    def native_failure(*_args, **_kwargs):
        raise NotImplementedError("native operator deliberately refused this input")

    monkeypatch.setattr(executor.universal_dispatcher, "dispatch", native_failure)
    with pytest.raises(NotImplementedError, match="deliberately refused"):
        executor._execute_fallback_eager(
            "add", [torch.ones(2), torch.ones(2)], {},
        )


# --------------------------------------------------------------------------
# Adapter repairs
# --------------------------------------------------------------------------

def test_view_uses_its_own_parameter_name(dispatcher):
    """`aten::view` takes `size`; routing it through the reshape adapter, which
    only knows `shape`, silently returned the input unchanged."""
    x = torch.randn(4, 4)
    assert tuple(dispatcher.dispatch("aten::view", [x], {"size": (16,)}).shape) == (16,)
    assert tuple(dispatcher.dispatch("aten::view", [x, [16]], {}).shape) == (16,)


def test_view_still_returns_a_view(dispatcher):
    x = torch.randn(4, 4)
    out = dispatcher.dispatch("aten::view", [x], {"size": (16,)})
    assert out.data_ptr() == x.data_ptr()


def test_reshape_uses_its_own_parameter_name(dispatcher):
    x = torch.randn(4, 4)
    assert tuple(dispatcher.dispatch("aten::reshape", [x], {"shape": (2, 8)}).shape) == (2, 8)


@pytest.mark.parametrize("operation", ["aten::reshape", "aten::view"])
def test_missing_shape_is_refused_not_substituted(dispatcher, operation):
    """The old adapter logged a warning and reused the input's own shape, so a
    missing argument looked like a successful no-op."""
    x = torch.randn(4, 5)
    with pytest.raises(Exception) as excinfo:
        dispatcher.dispatch(operation, [x], {})
    assert not isinstance(excinfo.value, type(None))


def test_reshape_does_not_guess_an_incompatible_shape(dispatcher):
    """The old adapter, given an incompatible shape, invented one -- including
    hardcoded GPT-2 batch/sequence factorizations -- instead of raising."""
    x = torch.randn(4, 5)  # 20 elements
    with pytest.raises(RuntimeError):
        dispatcher.dispatch("aten::reshape", [x], {"shape": (3, 7)})


# --------------------------------------------------------------------------
# Division regression
# --------------------------------------------------------------------------

def test_division_captures_an_operator_that_exists():
    """`LazyTensor.__truediv__` named the operation `truediv`, which exists in
    none of torch.ops.aten, torch, or torch.Tensor, so remote division could
    never resolve. Its siblings already used ATen names."""
    assert not hasattr(torch.ops.aten, "truediv")
    assert not hasattr(torch, "truediv")

    import inspect

    from djinn.frontend.core.lazy_tensor import LazyTensor

    source = inspect.getsource(LazyTensor.__truediv__)
    assert "'div'" in source, "division must be captured as aten::div"
    assert "'truediv'" not in source


def test_div_dispatches(dispatcher):
    a, b = torch.randn(3, 4), torch.randn(3, 4)
    out = dispatcher.dispatch("aten::div", [a, b], {})
    assert torch.allclose(out, a / b)
