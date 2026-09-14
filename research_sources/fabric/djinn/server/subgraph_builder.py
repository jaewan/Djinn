"""Backward-compat shim: moved to djinn.frontend.graph.subgraph_builder.

Subgraph construction is client-side work needed by materialization, so it now
lives on the client-safe frontend layer. Worker-side callers keep this path.
"""
from djinn.frontend.graph.subgraph_builder import (  # noqa: F401
    RemoteSubgraph,
    SubgraphBuilder,
)
