from __future__ import annotations

import pytest

from scripts.asplos_r2_residency_reduce_v2 import (
    DEFER,
    INDETERMINATE,
    PASS,
    reduce_population,
)
from scripts.asplos_r2_residency_finalize_v2 import plant_receipt, row_filename


def row(i: int, *, qualifies: bool = False, unavailable: bool = False) -> dict:
    domain = ["vision", "audio", "nlp", "diffusion"][i % 4]
    maintainer = ["a", "b", "c", "d"][i % 4]
    return {
        "id": f"m{i}",
        "domain": domain,
        "maintainer": maintainer,
        "status": "unavailable" if unavailable else "measured",
        "identity": {"revision": "frozen"},
        "q1_passes": qualifies,
        "q2_passes": False,
        "q3_passes": False,
        "byte_quantities": {},
        "phase_frontier": [],
        "always_resident_bytes": 0,
        "temporal_validation": {},
        "unavailable_reason": {"type": "Plant"} if unavailable else None,
        "incumbent_category": "explicit public-module offload plus whole-model LRU",
        "compile_capture": {"status": "measured", "graph_count": 1, "graph_break_count": 0},
        "v1_physical_subset": False,
    }


def run(rows: list[dict], **overrides):
    kwargs = {
        "expected_ids": {r["id"] for r in rows},
        "plants_passed": True,
        "identity_complete": True,
    }
    kwargs.update(overrides)
    return reduce_population(rows, **kwargs)


def test_pass_plant_at_exact_six_of_eighteen_boundary():
    rows = [row(i, qualifies=i < 6) for i in range(18)]
    assert run(rows)["population_gate"] == PASS


def test_defer_plant_is_not_hard_coded_to_pass():
    rows = [row(i, qualifies=i < 5) for i in range(18)]
    assert run(rows)["population_gate"] == DEFER


def test_seven_unavailable_is_indeterminate_boundary():
    rows = [row(i, unavailable=i < 7) for i in range(18)]
    result = run(rows)
    assert result["population_gate"] == INDETERMINATE
    assert result["unavailable_entries"] == 7


@pytest.mark.parametrize("failure", ["missing", "plants", "identity", "frame"])
def test_every_frozen_indeterminacy_trigger_is_live(failure):
    rows = [row(i) for i in range(18)]
    kwargs = {}
    if failure == "missing":
        rows[0].pop("compile_capture")
    elif failure == "plants":
        kwargs["plants_passed"] = False
    elif failure == "identity":
        kwargs["identity_complete"] = False
    else:
        kwargs["expected_ids"] = {f"different{i}" for i in range(18)}
    assert run(rows, **kwargs)["population_gate"] == INDETERMINATE


def test_diffusion_only_qualifiers_defer_even_at_six():
    rows = [row(i, qualifies=i < 6) for i in range(18)]
    for item in rows[:6]:
        item["domain"] = "diffusion"
    assert run(rows)["population_gate"] == DEFER


def test_finalizer_reexecutes_all_three_plants():
    receipt = plant_receipt()
    assert receipt["all_passed"]
    assert set(receipt["cases"]) == {
        "pass_6_of_18", "defer_5_of_18", "indeterminate_7_unavailable"
    }


def test_row_filename_is_portable_and_injective_for_frame_ids():
    names = {row_filename(f"owner/model-{i}") for i in range(18)}
    assert len(names) == 18
    assert all("/" not in name for name in names)
