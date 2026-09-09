"""A ring-streamed model must not be placed on the device wholesale.

This is a regression test for a defect that made the capacity mechanism
inoperative while reporting itself active. On OPT-30B the ring installed
correctly -- 52 blocks, 13 resident, 39 streamed, hooks on 52/52, backed by the
VMU Text tail -- and then `HybridExecutor._ensure_model_on_gpu` moved every
parameter to the device before the first forward. For a model larger than the
card that is an immediate CUDA OOM (56.5 GB onto 44.45 GiB); for a model that
fits it silently defeats streaming and holds the whole model resident.

The weight hooks bind parameters to ring memory at forward time -- resident
blocks to a fixed view, streamed blocks to a slot -- so parameters are supposed
to stay on the host until a hook binds them. Buffers are different: they are not
redirected by the hooks, so leaving one on the host is a device-mismatch error
inside the forward, and they must still be placed.

Both directions are asserted. Testing only the streamed case would pass if the
move were removed for every model, which would break every ordinary model.
"""
import pytest
import torch
import torch.nn as nn

from djinn.server.hybrid_executor import HybridExecutor

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="device placement requires CUDA"
)


class _Stub:
    """Minimal stand-in exposing only what _ensure_model_on_gpu touches."""

    def __init__(self):
        self.vmu = type("V", (), {"device": torch.device("cuda:0")})()
        self.model_cache = {}


class _WithBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.register_buffer("mask", torch.ones(4))


def _ensure(model):
    return HybridExecutor._ensure_model_on_gpu(_Stub(), model)


def test_ring_streamed_model_keeps_parameters_on_host():
    model = _WithBuffer()
    model._djinn_ring_streaming = object()          # marker set by attach_ring_streaming
    out = _ensure(model)
    assert all(p.device.type == "cpu" for p in out.parameters()), (
        "parameters of a ring-streamed model were moved to the device; the block "
        "hooks bind them to ring memory and this move defeats streaming"
    )


def test_ring_streamed_model_still_places_buffers():
    model = _WithBuffer()
    model._djinn_ring_streaming = object()
    out = _ensure(model)
    assert out.mask.device.type == "cuda", (
        "buffers are not redirected by the weight hooks, so a buffer left on the "
        "host is a device-mismatch error inside the forward"
    )


def test_unstreamed_model_is_still_moved():
    """Guards the skip from becoming universal."""
    model = _WithBuffer()
    assert not hasattr(model, "_djinn_ring_streaming")
    out = _ensure(model)
    assert all(p.device.type == "cuda" for p in out.parameters()), (
        "an ordinary model must still be placed on the device"
    )
