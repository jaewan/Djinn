import hashlib
import json

from OSDI_Evaluation.shared_tensor.mixed_activity_campaign import cells, make_plan


def test_plan_fixes_retained_state_and_sweeps_participation():
    matrix = cells()
    assert {cell["clients"] for cell in matrix} == {64}
    assert {cell["idle_clients"] for cell in matrix} == {60}
    assert {cell["clients"]-cell["dormant_clients"] for cell in matrix} == {4, 16, 32}
    assert all(cell["matched_onboarding"] and cell["shared_capability_onboarding"]
               and cell["turns"] == 6 for cell in matrix)
    assert all(cell["lease_seconds"] == 5.0 for cell in matrix)
    assert all(cell["idle_atomic_phase"] and not cell["atomic_phase"] for cell in matrix)


def test_plan_counterbalances_primary_and_separates_profile():
    plan = make_plan("source", repetitions=2)
    primary = [item for item in plan["acquisitions"] if not item["diagnostic"]]
    diagnostic = [item for item in plan["acquisitions"] if item["diagnostic"]]
    assert len(primary) == 12 and len(diagnostic) == 1
    for workload in {item["workload"] for item in primary}:
        first = [item["arm"] for item in primary
                 if item["workload"] == workload and item["repeat"] == 0]
        second = [item["arm"] for item in primary
                  if item["workload"] == workload and item["repeat"] == 1]
        assert first == list(reversed(second))
    assert diagnostic[0]["arm"] == "djinn" and diagnostic[0]["config"]["profile"]
