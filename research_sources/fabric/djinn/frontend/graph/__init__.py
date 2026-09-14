"""Client-safe graph construction and caching for remote submission.

These modules build and cache the subgraph a client sends to a worker, so they
run on the CPU-only client and must never live behind ``djinn.server``.  They
were relocated here from ``djinn.server`` because ``LazyTensor.materialize()``
needs them on the remote path: the pure-client path, not the optional local
executor.  ``djinn.server`` keeps re-export shims for worker-side callers.

Imports are kept lazy so that ``import djinn`` does not pull torch-heavy graph
code before it is needed.
"""

__all__ = [
    "CostCalculator",
    "CostEstimate",
    "FragmentationConfig",
    "MemoryEstimator",
    "RemoteSubgraph",
    "SmartSubgraphBuilder",
    "SubgraphBuilder",
    "SubgraphCache",
    "SubgraphFragment",
    "get_subgraph_cache",
]

_LAZY_EXPORTS = {
    "SubgraphBuilder": ".subgraph_builder",
    "RemoteSubgraph": ".subgraph_builder",
    "SubgraphCache": ".subgraph_cache",
    "get_subgraph_cache": ".subgraph_cache",
    "SmartSubgraphBuilder": ".smart_subgraph_builder",
    "FragmentationConfig": ".smart_subgraph_builder",
    "SubgraphFragment": ".smart_subgraph_builder",
    "CostEstimate": ".smart_subgraph_builder",
    "MemoryEstimator": ".smart_subgraph_builder",
    "CostCalculator": ".smart_subgraph_builder",
}


def __getattr__(name):
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(module_path, __name__)
    return getattr(module, name)


def __dir__():
    return sorted(__all__)
