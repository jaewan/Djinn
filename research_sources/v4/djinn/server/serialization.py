"""Backward-compat shim: the tensor wire codec moved to djinn.wire.serialization.

This codec is CUDA-free (torch/numpy/io only) and is shared by the client wire
path and the server, so it now lives under djinn.wire to keep the client off
djinn.server. This shim re-exports the same objects so existing
``djinn.server.serialization`` imports -- including in frozen server modules --
keep working unchanged.
"""
from djinn.wire.serialization import (  # noqa: F401
    FORMAT_NUMPY,
    FORMAT_TORCH,
    HEADER_SIZE,
    serialize_tensor,
    deserialize_tensor,
    measure_serialization_overhead,
    deserialize_tensor_from_dict,
    get_serialization_stats,
)
