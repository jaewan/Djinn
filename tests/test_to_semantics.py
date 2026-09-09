"""`Tensor.to` must not be a blanket materialization trigger.

`to` was matched by name with no look at its arguments, so every `.to(...)`
pulled a LazyTensor off the remote path -- including dtype-only conversions and
no-ops. An end-to-end probe caught the consequence: after `.to(torch.float64)` a
remote tensor came back as a concrete CPU `Tensor`, so a later mixed-dtype
`torch.mm` silently succeeded where native PyTorch raises.

Repairing that exposed two more defects behind it, both pinned here: the
resulting LazyTensor reported the wrong dtype and an empty shape, and the `to`
adapter dropped the conversion entirely so materialized values came back in the
source dtype.
"""

from __future__ import annotations

import pytest
import torch

from djinn.frontend.core.lazy_tensor import LazyTensor
from djinn.frontend.core.to_semantics import ToDisposition, classify_to


@pytest.fixture()
def lazy():
    return LazyTensor("aten::add", [torch.randn(2, 2), torch.randn(2, 2)], {})


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "args,kwargs,expected",
    [
        ((torch.float16,), {}, ToDisposition.REMOTE_LAZY),
        ((), {"dtype": torch.float64}, ToDisposition.REMOTE_LAZY),
        ((), {}, ToDisposition.REMOTE_LAZY),
        ((), {"copy": True}, ToDisposition.REMOTE_LAZY),
        ((), {"non_blocking": True}, ToDisposition.REMOTE_LAZY),
        ((), {"memory_format": torch.contiguous_format}, ToDisposition.REMOTE_LAZY),
        (("remote_accelerator:0",), {}, ToDisposition.REMOTE_LAZY),
        (("cpu",), {}, ToDisposition.MATERIALIZE_TO_HOST),
        ((), {"device": "cpu"}, ToDisposition.MATERIALIZE_TO_HOST),
        ((torch.device("cpu"),), {}, ToDisposition.MATERIALIZE_TO_HOST),
        (("cuda:0",), {}, ToDisposition.UNSUPPORTED),
    ],
)
def test_classification_covers_every_to_overload(args, kwargs, expected):
    assert classify_to(torch.randn(2, 2), args, kwargs).disposition == expected


def test_to_other_adopts_the_other_tensors_placement():
    """`to(other)` takes the other tensor's device and dtype."""
    request = classify_to(torch.randn(2, 2), (torch.randn(1, dtype=torch.float64),), {})
    assert request.disposition == ToDisposition.MATERIALIZE_TO_HOST
    assert request.target_dtype == torch.float64


def test_an_unparseable_device_is_refused_not_ignored():
    """Returning "no device" for an unrecognized string would silently turn a
    transfer request into a dtype-only conversion."""
    assert classify_to(torch.randn(2, 2), ("not_a_device",), {}).disposition == (
        ToDisposition.UNSUPPORTED
    )


# --------------------------------------------------------------------------
# Interception behavior
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "call",
    [
        lambda t: t.to(torch.float16),
        lambda t: t.to(torch.float32),          # no-op
        lambda t: t.to(copy=True),
        lambda t: t.to(memory_format=torch.contiguous_format),
    ],
)
def test_conversions_without_a_device_stay_lazy(lazy, call):
    assert isinstance(call(lazy), LazyTensor), (
        "A conversion with no target device left the remote path. This is the "
        "defect that let a mixed-dtype mm silently succeed remotely."
    )


@pytest.mark.parametrize("call", [lambda t: t.to("cpu"), lambda t: t.to(device="cpu"), lambda t: t.cpu()])
def test_host_transfers_still_materialize(lazy, call):
    result = call(lazy)
    assert isinstance(result, torch.Tensor) and not isinstance(result, LazyTensor)


def test_third_device_is_refused(lazy):
    from djinn.errors import RemoteExecutionError

    with pytest.raises(RemoteExecutionError):
        lazy.to("cuda:0")


# --------------------------------------------------------------------------
# Metadata fidelity of the now-lazy result
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float16, torch.float64, torch.float32])
def test_lazy_to_reports_the_target_dtype_and_keeps_its_shape(lazy, dtype):
    reference = torch.randn(2, 2)
    converted = lazy.to(dtype)
    native = reference.to(dtype)
    assert converted.dtype == native.dtype, (
        "`__new__` inferred the dtype and `__init__` discarded it, so the "
        "LazyTensor reported float32 for every conversion."
    )
    assert tuple(converted.shape) == tuple(native.shape), (
        "`to` had no shape rule, so the LazyTensor reported an empty shape."
    )


def test_positional_dtype_is_inferred():
    """`x.to(torch.float16)` passes the dtype positionally, not as a kwarg."""
    result = LazyTensor("aten::to", [torch.randn(2, 2), torch.float16], {})
    assert result.dtype == torch.float16


def test_exact_dispatch_applies_the_conversion():
    """The removed `to` adapter read the dtype only from kwargs and had a stale
    import; exact dispatch handles every form."""
    from djinn.frontend.core.universal_dispatcher import get_universal_dispatcher

    dispatcher = get_universal_dispatcher()
    x = torch.randn(2, 2)
    assert dispatcher.dispatch("aten::to", [x, torch.float64], {}).dtype == torch.float64
    assert dispatcher.dispatch("aten::to", [x], {"dtype": torch.float16}).dtype == torch.float16
    assert "to" not in dispatcher.special_handlers
