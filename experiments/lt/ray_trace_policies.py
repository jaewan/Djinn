"""Equal-information policy abstractions for specialized diffusion incumbents.

These deterministic policies expose the decision surfaces described by the
SoCC'25 production-diffusion paper and Rock (CLUSTER'25).  They are explicitly
not reimplementations of unavailable production systems.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ComponentFact:
    identity: str
    component_type: str
    size_bytes: int
    load_cost_ms: float
    reuse_probability: float
    popularity: float

    def validate(self) -> None:
        if not self.identity or self.component_type not in {"base", "lora", "controlnet", "other"}:
            raise ValueError("invalid component identity/type")
        if self.size_bytes <= 0 or self.load_cost_ms < 0:
            raise ValueError("invalid component size/load cost")
        if not 0 <= self.reuse_probability <= 1 or not 0 <= self.popularity <= 1:
            raise ValueError("probabilities must be in [0, 1]")


class ProductionDiffusionPolicy:
    """Global/cache-prefetch decision surface from the SoCC'25 system.

    Static frequent pairs may use a frozen fast template.  Dynamic requests load
    the base first and prefetch adapters concurrently.  Eviction uses reuse,
    load-cost, type and footprint rather than LRU alone.
    """

    def __init__(self, *, fast_pairs: Iterable[tuple[str, str]] = ()):
        self.fast_pairs = {tuple(pair) for pair in fast_pairs}

    def request_plan(self, component_ids: Sequence[str]) -> dict:
        ids = tuple(component_ids)
        fast_pair = len(ids) == 2 and ids in self.fast_pairs
        return {
            "template": "precomputed_fast_pair" if fast_pair else "dynamic",
            "load_order": list(ids) if fast_pair else sorted(
                ids, key=lambda item: 0 if item.startswith("base:") else 1),
            "prefetch_concurrently": not fast_pair and len(ids) > 1,
        }

    @staticmethod
    def retention_utility(fact: ComponentFact) -> float:
        fact.validate()
        type_weight = {"base": 1.25, "lora": 1.0, "controlnet": 1.1, "other": 0.9}[
            fact.component_type]
        return type_weight * (fact.reuse_probability + fact.popularity) * \
            (1.0 + fact.load_cost_ms) / fact.size_bytes

    def eviction_order(self, facts: Iterable[ComponentFact]) -> list[str]:
        """Lowest multidimensional retention utility is evicted first."""
        return [fact.identity for fact in sorted(
            facts, key=lambda item: (self.retention_utility(item), item.identity))]

    @staticmethod
    def desired_instances(*, arrival_rate: float, service_rate_per_instance: float,
                          target_utilization: float, minimum: int = 1) -> int:
        if arrival_rate < 0 or service_rate_per_instance <= 0 or not 0 < target_utilization <= 1:
            raise ValueError("invalid scaling facts")
        import math
        return max(minimum, math.ceil(
            arrival_rate / (service_rate_per_instance * target_utilization)))


@dataclass(frozen=True)
class RockTask:
    task_id: str
    size: float
    adapter_load_ms: float
    service_ms: float
    latency_sensitivity: float
    adapters: frozenset[str]

    @property
    def features(self) -> tuple[float, float, float, float]:
        return (self.size, self.adapter_load_ms, self.service_ms,
                self.latency_sensitivity)


@dataclass(frozen=True)
class RockNode:
    node_id: str
    cached_adapters: frozenset[str]
    utilization: float


class RockPolicy:
    """Heterogeneous queue and multilevel LoRA placement abstraction.

    Queue centroids are fitted only on a training window and supplied here; this
    prevents confirmatory replay from learning from future trace events.
    """

    def __init__(self, queue_centroids: Sequence[Sequence[float]]):
        if not queue_centroids or any(len(c) != 4 for c in queue_centroids):
            raise ValueError("Rock abstraction requires four-dimensional centroids")
        self.centroids = [tuple(float(v) for v in c) for c in queue_centroids]

    def queue(self, task: RockTask) -> int:
        return min(range(len(self.centroids)), key=lambda index: sum(
            (a - b) ** 2 for a, b in zip(task.features, self.centroids[index])))

    @staticmethod
    def node_score(task: RockTask, node: RockNode) -> float:
        affinity = (len(task.adapters & node.cached_adapters) / len(task.adapters)
                    if task.adapters else 1.0)
        utilization_balance = 1.0 - abs(node.utilization - 0.7)
        inverse_cost = 1.0 / max(1e-9, task.service_ms + task.adapter_load_ms)
        return 0.6 * affinity + 0.3 * utilization_balance + 0.1 * inverse_cost

    def choose_node(self, task: RockTask, nodes: Sequence[RockNode]) -> str:
        if not nodes:
            raise ValueError("at least one node is required")
        return max(nodes, key=lambda node: (self.node_score(task, node),
                                            node.node_id)).node_id

    @staticmethod
    def adapter_tier(*, reuse_probability: float, gpu_threshold: float = 0.7,
                     host_threshold: float = 0.2) -> str:
        if not 0 <= reuse_probability <= 1 or not 0 <= host_threshold <= gpu_threshold <= 1:
            raise ValueError("invalid placement thresholds")
        if reuse_probability >= gpu_threshold:
            return "gpu"
        if reuse_probability >= host_threshold:
            return "host"
        return "object_store"
