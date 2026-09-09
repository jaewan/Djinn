from __future__ import annotations

import sys
from pathlib import Path


LT = Path(__file__).resolve().parents[1] / "experiments" / "lt"
sys.path.insert(0, str(LT))

from ray_trace_policies import (  # noqa: E402
    ComponentFact, ProductionDiffusionPolicy, RockNode, RockPolicy, RockTask,
)


def test_production_diffusion_abstraction_uses_fast_pair_prefetch_cost_and_scale():
    policy = ProductionDiffusionPolicy(fast_pairs=[("base:a", "lora:x")])
    assert policy.request_plan(["base:a", "lora:x"])["template"] == "precomputed_fast_pair"
    dynamic = policy.request_plan(["lora:y", "base:b"])
    assert dynamic["load_order"] == ["base:b", "lora:y"]
    assert dynamic["prefetch_concurrently"] is True
    facts = [
        ComponentFact("cheap", "lora", 10, 1, 0.1, 0.1),
        ComponentFact("costly", "base", 10, 20, 0.9, 0.9),
    ]
    assert policy.eviction_order(facts) == ["cheap", "costly"]
    assert policy.desired_instances(arrival_rate=17, service_rate_per_instance=10,
                                    target_utilization=0.8) == 3


def test_rock_abstraction_queues_scores_affinity_and_places_across_tiers():
    policy = RockPolicy([(0, 0, 0, 0), (10, 10, 10, 1)])
    task = RockTask("t", 9, 9, 9, 1, frozenset({"a", "b"}))
    assert policy.queue(task) == 1
    nodes = [
        RockNode("cold", frozenset(), 0.7),
        RockNode("warm", frozenset({"a", "b"}), 0.8),
    ]
    assert policy.choose_node(task, nodes) == "warm"
    assert [policy.adapter_tier(reuse_probability=p) for p in (0.9, 0.4, 0.1)] == [
        "gpu", "host", "object_store"]
