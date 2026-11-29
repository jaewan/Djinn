"""Prospective batch selection and budget/lifecycle evidence cannot be weakened."""

import copy
import json

import pytest

from .audit_qualification import AuditError, FIXED_RESOURCE_PROFILE, audit_campaign
from .budget_frontier import BATCHES, evaluate, select_batches
from .test_qualify import mutate, packet, write  # noqa: F401


MIB = 1024**2
LIFECYCLE_SCOPE = (
    "worker launch through last client close; includes imports, setup, validation, "
    "coordination and survivor checks; excludes ballast/oracle/final inspector"
)


def _cell(arm, count, batch, repeat, median, *, throughput=100, lifecycle=100):
    return dict(
        cell=f"r{repeat}-n{count}-{arm}", passed=True, arm=arm,
        clients=count, batch_heads=batch, median_ms=median,
        useful_turns_per_second=throughput, lifecycle_to_last_close_ms=lifecycle,
    )


@pytest.fixture
def frontier():
    medians = {
        "djinn": {6: (90, 10), 12: (30, 30), 144: (5, 100)},
        "central": {6: (90, 90), 12: (30, 30), 144: (10, 20)},
    }
    return {
        batch: dict(passed=True, cells=[
            _cell(arm, 1, batch, repeat, median)
            for arm in ("djinn", "central")
            for repeat, median in enumerate(medians[arm][batch])
        ]) for batch in BATCHES
    }


def test_selection_uses_both_repetitions_and_independent_arm_batches(frontier):
    assert select_batches(frontier) == {"djinn": 12, "central": 144}


def test_selection_ties_choose_smaller_batch_independently(frontier):
    for cell in frontier[6]["cells"]:
        if cell["arm"] == "djinn":
            cell["median_ms"] = 30
    for cell in frontier[12]["cells"]:
        if cell["arm"] == "central":
            cell["median_ms"] = 15
    assert select_batches(frontier) == {"djinn": 6, "central": 12}


@pytest.mark.parametrize("fault", [
    "missing_batch", "failed_campaign", "failed_slow_repeat", "missing_repeat",
    "wrong_batch", "wrong_clients", "duplicate_repeat",
])
def test_selection_refuses_incomplete_failed_or_changed_matrix(frontier, fault):
    if fault == "missing_batch":
        del frontier[144]
    elif fault == "failed_campaign":
        frontier[144]["passed"] = False
    elif fault == "failed_slow_repeat":
        frontier[144]["cells"][1]["passed"] = False
    elif fault == "missing_repeat":
        frontier[144]["cells"].pop(1)
    elif fault == "wrong_batch":
        frontier[144]["cells"][1]["batch_heads"] = 6
    elif fault == "wrong_clients":
        frontier[144]["cells"][1]["clients"] = 2
    else:
        frontier[144]["cells"][1] = copy.deepcopy(frontier[144]["cells"][0])
    with pytest.raises(ValueError):
        select_batches(frontier)


@pytest.fixture
def threshold_study():
    choices = dict(djinn=12, central=144)
    frontier = {}
    for batch in BATCHES:
        cells = []
        for arm in ("djinn", "central"):
            median = (125 if arm == "djinn" else 100) if batch == choices[arm] else 1000
            cells.extend(_cell(arm, 1, batch, repeat, median,
                               throughput=1 if arm == "djinn" else 100,
                               lifecycle=150 if arm == "djinn" else 100)
                         for repeat in (0, 1))
        frontier[batch] = dict(passed=True, cells=cells)
    selected = dict(passed=True, cells=[
        _cell(arm, count, choices[arm], repeat,
              125 if arm == "djinn" else 100,
              throughput=80 if arm == "djinn" else 100,
              lifecycle=150 if arm == "djinn" else 100)
        for count in (2, 4) for arm in ("djinn", "central") for repeat in (0, 1)
    ])
    return frontier, selected, choices


def test_engineering_targets_include_boundaries_without_asserting_application_value(threshold_study):
    result = evaluate(*threshold_study)
    assert result["safety_pass"]
    assert result["all_engineering_targets_pass"]
    assert result["application_benefit_established"] is False
    assert result["comparisons"][0]["throughput_target_pass"] is None
    for row in result["comparisons"]:
        assert row["warm_ratio"] == 1.25
        assert row["lifecycle_ratio"] == 1.5
        assert row["arms"]["djinn"]["batch_heads"] == 12
        assert row["arms"]["central"]["batch_heads"] == 144
        if row["clients"] > 1:
            assert row["throughput_ratio"] == 0.8


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("metric,value,flag", [
    ("median_ms", 125.001, "warm_target_pass"),
    ("lifecycle_to_last_close_ms", 150.001, "lifecycle_target_pass"),
    ("useful_turns_per_second", 79.999, "throughput_target_pass"),
])
def test_each_engineering_target_fails_independently(threshold_study, count, metric, value, flag):
    if count == 1 and metric == "useful_turns_per_second":
        pytest.skip("throughput target is prospectively limited to N=2/4")
    frontier, selected, choices = threshold_study
    source = frontier[choices["djinn"]] if count == 1 else selected
    for cell in source["cells"]:
        if cell["arm"] == "djinn" and cell["clients"] == count:
            cell[metric] = value
    result = evaluate(frontier, selected, choices)
    assert result["safety_pass"]
    assert not result["all_engineering_targets_pass"]
    target = next(row for row in result["comparisons"] if row["clients"] == count)
    assert target[flag] is False
    assert all(target[name] is not False for name in (
        "warm_target_pass", "lifecycle_target_pass", "throughput_target_pass"
    ) if name != flag)


@pytest.mark.parametrize("fault", ["choices", "failed", "missing", "changed_batch", "failed_cell"])
def test_decision_requires_complete_selected_matrix(threshold_study, fault):
    frontier, selected, choices = threshold_study
    if fault == "choices":
        choices["djinn"] = 6
    elif fault == "failed":
        selected["passed"] = False
    elif fault == "missing":
        selected["cells"].pop()
    elif fault == "changed_batch":
        selected["cells"][0]["batch_heads"] = 144
    else:
        selected["cells"][0]["passed"] = False
    with pytest.raises(ValueError):
        evaluate(frontier, selected, choices)


def test_per_order_ratios_pair_repeat_identity_not_list_position(threshold_study):
    frontier, selected, choices = threshold_study
    for cell in selected["cells"]:
        if cell["clients"] == 2:
            repeat = int(cell["cell"][1])
            cell["median_ms"] = ({"djinn": (100, 200), "central": (50, 400)})[cell["arm"]][repeat]
    expected = evaluate(frontier, selected, choices)
    central = [cell for cell in selected["cells"] if cell["arm"] == "central"]
    djinn = [cell for cell in selected["cells"] if cell["arm"] == "djinn"]
    selected["cells"] = djinn + list(reversed(central))
    actual = evaluate(frontier, selected, choices)
    expected_row = next(row for row in expected["comparisons"] if row["clients"] == 2)
    actual_row = next(row for row in actual["comparisons"] if row["clients"] == 2)
    assert actual_row["per_order_warm_ratios"] == expected_row["per_order_warm_ratios"] == [2, 0.5]


@pytest.fixture
def budget_packet(packet):
    mutate(packet / "CONTRACT.json", lambda value: value.update(
        batch_heads=12, batch_heads_by_arm=dict(djinn=12, central=144),
        region_temporary_bytes=512*MIB, retained_and_wire_bytes=512*MIB,
        lifecycle_timing="worker launch through last client close",
        resource_profile=dict(FIXED_RESOURCE_PROFILE),
    ))
    for directory in packet.glob("r*-n*-*"):
        config = json.loads((directory / "config.json").read_text())
        arm = config["arm"]
        config.update(
            batch_heads=12 if arm == "djinn" else 144,
            region_temporary_bytes=512*MIB if arm == "djinn" else 0,
            worker_backing_bytes=1024*MIB,
            worker_environment=dict(
                DJINN_REMOTE_REGION_TEMPORARY_BYTES=str(512*MIB),
                DJINN_REMOTE_TENSOR_MAX_BYTES=str(512*MIB),
                DJINN_REMOTE_TENSOR_WORKER_BYTES=str(1024*MIB),
                DJINN_REMOTE_TENSOR_HOST_BYTES=str(1024*MIB),
                DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(1024*MIB),
            ),
            worker_command=["python", "serve", "--worker-bytes", str(1024*MIB),
                            "--host-bytes", str(1024*MIB)],
        )
        write(directory / "config.json", config)
        if arm == "central":
            mutate(directory / "drain.json", lambda value: value.update(
                worker_bytes=1024*MIB, host_bytes=1024*MIB,
            ))
        clients = []
        for path in directory.glob("client-*.json"):
            client = json.loads(path.read_text())
            if arm == "djinn":
                client["negotiated_profile"] = dict(
                    max_bytes=512*MIB, region_temporary_bytes=512*MIB,
                    region_budget_schema="djinn.remote-region-budget/1",
                )
                write(path, client)
            clients.append(client)
        mutate(directory / "RESULT.json", lambda value: value.update(
            worker_started_ns=500_000_000, model_ready_ns=750_000_000,
            worker_and_model_onboarding_ms=250,
            lifecycle_to_last_close_ms=(max(client["close_completed_ns"] for client in clients)
                                        - 500_000_000)/1e6,
            lifecycle_scope=LIFECYCLE_SCOPE,
        ))
    return packet


def test_budget_packet_audits_distinct_batches_and_reconstructed_lifecycle(budget_packet):
    report = audit_campaign(budget_packet)
    assert report["passed"], report["errors"]
    assert report["batch_heads_by_arm"] == dict(djinn=12, central=144)
    for cell in report["cells"]:
        assert cell["batch_heads"] == (12 if cell["arm"] == "djinn" else 144)
        assert cell["lifecycle_to_last_close_ms"] == (19512 if cell["clients"] == 1 else 19612)


@pytest.mark.parametrize("fault", [
    "cell_allowance", "worker_allowance", "client_allowance", "client_retained",
    "client_schema", "client_boolean", "missing_echo", "central_allowance",
    "worker_capacity", "worker_capacity_env", "host_capacity_env", "host_payload_env",
    "retained_env", "reserve", "central_actual_worker", "central_actual_host",
])
def test_budget_packet_rejects_profile_drift_despite_passed_summary(budget_packet, fault):
    cell = budget_packet / "r0-n1-djinn"
    if fault == "cell_allowance":
        mutate(cell / "config.json", lambda value: value.update(region_temporary_bytes=1024*MIB))
    elif fault in ("worker_allowance", "worker_capacity_env", "host_capacity_env", "host_payload_env", "retained_env"):
        field = {
            "worker_allowance": "DJINN_REMOTE_REGION_TEMPORARY_BYTES",
            "worker_capacity_env": "DJINN_REMOTE_TENSOR_WORKER_BYTES",
            "host_capacity_env": "DJINN_REMOTE_TENSOR_HOST_BYTES",
            "host_payload_env": "DJINN_HOST_PAYLOAD_LIMIT_BYTES",
            "retained_env": "DJINN_REMOTE_TENSOR_MAX_BYTES",
        }[fault]
        mutate(cell / "config.json", lambda value: value["worker_environment"].update({field: str(2048*MIB)}))
    elif fault == "worker_capacity":
        mutate(cell / "config.json", lambda value: value.update(worker_backing_bytes=2048*MIB))
    elif fault == "central_allowance":
        mutate(budget_packet / "r0-n1-central/config.json", lambda value: value.update(region_temporary_bytes=512*MIB))
    elif fault == "reserve":
        mutate(cell / "config.json", lambda value: value.update(gpu_reserve_mib=0))
    elif fault in ("central_actual_worker", "central_actual_host"):
        field = "worker_bytes" if fault == "central_actual_worker" else "host_bytes"
        mutate(budget_packet / "r0-n1-central/drain.json", lambda value: value.update({field: 2048*MIB}))
    elif fault == "missing_echo":
        mutate(cell / "client-0.json", lambda value: value.pop("negotiated_profile"))
    else:
        field, value = {
            "client_allowance": ("region_temporary_bytes", 1024*MIB),
            "client_retained": ("max_bytes", 1024*MIB),
            "client_schema": ("region_budget_schema", "unrecognized"),
            "client_boolean": ("region_temporary_bytes", True),
        }[fault]
        mutate(cell / "client-0.json", lambda client: client["negotiated_profile"].update({field: value}))
    assert not audit_campaign(budget_packet)["passed"]


@pytest.mark.parametrize("field", list(FIXED_RESOURCE_PROFILE))
def test_budget_packet_cannot_redeclare_larger_profile_after_results(budget_packet, field):
    mutate(budget_packet / "CONTRACT.json", lambda value: value["resource_profile"].update(
        {field: 2 * FIXED_RESOURCE_PROFILE[field]},
    ))
    with pytest.raises(AuditError, match="resource profile"):
        audit_campaign(budget_packet)


@pytest.mark.parametrize("fault", ["sum_client_lifecycles", "warm_only", "false_onboarding", "late_worker", "scope"])
def test_budget_packet_rejects_false_lifecycle_endpoints(budget_packet, fault):
    directory = budget_packet / "r0-n2-djinn"
    if fault == "sum_client_lifecycles":
        value = sum(json.loads(path.read_text())["lifecycle_wall_ms"]
                    for path in directory.glob("client-*.json"))
        mutate(directory / "RESULT.json", lambda result: result.update(lifecycle_to_last_close_ms=value))
    elif fault == "warm_only":
        mutate(directory / "RESULT.json", lambda result: result.update(lifecycle_to_last_close_ms=32))
    elif fault == "false_onboarding":
        mutate(directory / "RESULT.json", lambda result: result.update(worker_and_model_onboarding_ms=1))
    elif fault == "late_worker":
        mutate(directory / "RESULT.json", lambda result: result.update(worker_started_ns=5_000_000_000))
    else:
        mutate(directory / "RESULT.json", lambda result: result.update(lifecycle_scope="warm turns only"))
    assert not audit_campaign(budget_packet)["passed"]


def test_budget_packet_rejects_swapped_arm_batches(budget_packet):
    for arm, batch in (("djinn", 144), ("central", 12)):
        mutate(budget_packet / f"r0-n1-{arm}/config.json", lambda value: value.update(batch_heads=batch))
    assert not audit_campaign(budget_packet)["passed"]
