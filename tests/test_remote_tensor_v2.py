"""H-GSC1 frontend gate: native storage/view semantics without adapters."""

from __future__ import annotations

import pytest
import torch

from djinn.frontend.core.remote_tensor_v2 import (
    LoopbackRemoteRuntime,
    RemoteTensorV2,
    RemoteTensorV2Error,
)
from experiments.lt import inputs as I
from experiments.lt import programs as P


def test_p2_view_mutation_matches_native_topology_and_values():
    data = I.make()
    native_base = data["p2_base"].clone()
    expected = P.p2_view_mutation(
        native_base, data["p2_delta"].clone(), I.P2_K,
    )

    runtime = LoopbackRemoteRuntime()
    remote_base = runtime.wrap(data["p2_base"].clone())
    remote_delta = runtime.wrap(data["p2_delta"].clone())
    actual = P.p2_view_mutation(remote_base, remote_delta, I.P2_K)

    assert actual[0] is remote_base
    assert [item.storage_id for item in actual] == [remote_base.storage_id] * 3
    assert [tuple(item.shape) for item in actual] == [tuple(x.shape) for x in expected]
    assert [tuple(item.stride()) for item in actual] == [tuple(x.stride()) for x in expected]
    assert [item.storage_offset() for item in actual] == [x.storage_offset() for x in expected]
    for remote, native in zip(actual, expected):
        assert torch.equal(remote.materialize(), native)
    add = runtime.receipts[-1]
    assert add.operator == "aten::add_.Tensor"
    assert add.writes == (remote_base.storage_id,)


def test_mutable_return_and_out_preserve_input_identity():
    runtime = LoopbackRemoteRuntime()
    x = runtime.wrap(torch.arange(4.0))
    returned = x.add_(2)
    assert returned is x
    destination = runtime.wrap(torch.empty(4))
    out = torch.add(x, x, out=destination)
    assert out is destination
    assert torch.equal(destination.materialize(), torch.tensor([4.0, 6.0, 8.0, 10.0]))


def test_detach_is_a_distinct_alias_and_metadata_round_trips():
    runtime = LoopbackRemoteRuntime()
    x = runtime.wrap(torch.arange(6.0).reshape(2, 3))
    detached = x.detach()
    assert detached is not x
    assert detached.storage_id == x.storage_id
    assert tuple(detached.stride()) == tuple(x.stride())

    names, metadata = detached.__tensor_flatten__()
    rebuilt = RemoteTensorV2.__tensor_unflatten__(
        {names[0]: detached._meta}, metadata, detached.shape, detached.stride(),
    )
    assert rebuilt.storage_id == detached.storage_id
    assert rebuilt.remote_view == detached.remote_view


def test_mixing_remote_runtimes_fails_closed():
    a = LoopbackRemoteRuntime().wrap(torch.ones(2))
    b = LoopbackRemoteRuntime().wrap(torch.ones(2))
    with pytest.raises(RemoteTensorV2Error, match="mix remote runtimes"):
        torch.add(a, b)


def test_no_operator_specific_dunders_or_torch_function_path():
    assert RemoteTensorV2.__torch_function__ is torch._C._disabled_torch_function_impl
    for name in ("__add__", "__mul__", "__truediv__", "__matmul__"):
        assert name not in RemoteTensorV2.__dict__
