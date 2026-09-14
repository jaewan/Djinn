"""Backward-compat shim: moved to djinn.frontend.graph.smart_subgraph_builder.

Subgraph planning is client-side work needed by materialization, so it now lives
on the client-safe frontend layer. Worker-side callers keep this path.
"""
from djinn.frontend.graph.smart_subgraph_builder import (  # noqa: F401
    CostCalculator,
    CostEstimate,
    FragmentationConfig,
    MemoryEstimator,
    SmartSubgraphBuilder,
    SubgraphFragment,
)
