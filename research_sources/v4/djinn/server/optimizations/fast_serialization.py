"""Backward-compat shim: fast serialization moved to djinn.wire.fast_serialization.

CUDA-free serializer shared by client and server; relocated under djinn.wire so
the client wire path does not import djinn.server. Re-exports the public API so
existing ``djinn.server.optimizations.fast_serialization`` imports keep working.
"""
from djinn.wire.fast_serialization import (  # noqa: F401
    SerializationVersion,
    TensorMetadata,
    SubgraphMessage,
    FastSerializer,
    ProtocolNegotiator,
    get_protocol_negotiator,
)
