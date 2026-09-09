"""Guards on the G4 comparison itself, not on either arm's behaviour.

G4's conclusions are only worth as much as the symmetry of its setup. Four things
can silently break that symmetry, and all four are cheap to check:

1. **Arm R importing Djinn.** Protocol §9.6 invalidates the run if it does. A
   baseline that calls `build_continuation` is Djinn under Ray.
2. **A plant naming a case that does not exist.** The runner records such a case
   as `absent`, which is visible -- but a *typo'd* case name would quietly turn a
   real non-vacuity failure into a bookkeeping note, so the names are checked
   against the case registry here instead.
3. **The oracle drifting from the gates.** G4's alias digests are compared against
   the F10/F11 gates' published numbers, which requires `experiments/g4/oracle.py`
   to compute the same function as `scripts/djinn_emformer_rtt_gate.py`. It is a
   copy (the gate imports `djinn`, which the Ray actor may not), so the copy is
   held to the original.
4. **A vacuous refusal classifier.** If `classify` returned one constant, every
   `expect_refusal` case would pass.

The heavy G4 suites are not run here: they need a GPU, a Ray cluster, and several
minutes. `experiments/g4/run_g4.py` runs them and seals the artifact.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
G4 = ROOT / "experiments" / "g4"
sys.path.insert(0, str(G4))

ARM_R_FILES = ["ray_transactional.py", "arm_r_word_lm.py", "arm_r_emformer.py",
               "oracle.py", "workloads.py", "refusals.py"]


@pytest.mark.parametrize("name", ARM_R_FILES)
def test_arm_r_source_never_imports_djinn(name):
    """Static half of §9.6: no `djinn` import appears anywhere in Arm R's closure.

    `workloads.py` and `oracle.py` are included because the actor imports them, so
    a `djinn` import there would reach the actor just as surely.
    """
    tree = ast.parse((G4 / name).read_text())
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            offenders += [a.name for a in node.names if a.name.split(".")[0] == "djinn"]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] == "djinn":
                offenders.append(node.module)
    assert not offenders, (
        f"{name} imports {offenders}; G4 v2 §9.6 makes an Arm R that imports Djinn "
        "an invalid baseline, because it would be Djinn running under Ray"
    )


def test_every_plant_names_a_real_case():
    import plants
    import run_g4

    known = set().union(*run_g4.SUITE_OF_CASE.values())
    unknown = {}
    for name, entry in plants.catalogue().items():
        missing = [c for c in entry["must_fail"] if c not in known]
        if missing:
            unknown[name] = missing
    assert not unknown, (
        f"plants naming cases the harness never produces: {unknown}. Such a plant "
        "records 'absent' rather than proving anything."
    )


def test_every_load_bearing_row_has_a_plant_or_a_citation():
    """Protocol §4.2: every row marked `yes` needs a demonstrated failure path."""
    import plants

    yes_rows = {1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20}
    planted_ray = {row for e in plants.catalogue().values() if e["arm"] == "ray"
                   for row in e["rows"]}
    planted_djinn = {row for e in plants.catalogue().values() if e["arm"] == "djinn"
                     for row in e["rows"]}
    cited = {r for r, tests in plants.ARM_D_CITED_NON_VACUITY.items() if tests}

    # Row 12 is vacuous for Arm R: its representation is one state, so there is no
    # multi-state publication to be atomic about. Row 17 has no Arm D mechanism.
    missing_ray = yes_rows - planted_ray - {12}
    missing_djinn = yes_rows - planted_djinn - cited - {17}
    assert not missing_ray, f"Arm R rows with no plant: {sorted(missing_ray)}"
    assert not missing_djinn, f"Arm D rows with no plant or citation: {sorted(missing_djinn)}"


def test_cited_non_vacuity_tests_exist():
    """A citation to a test that does not exist is not evidence."""
    import plants

    missing = sorted({path for tests in plants.ARM_D_CITED_NON_VACUITY.values()
                      for path in tests if not (ROOT / path).exists()})
    assert not missing, f"cited non-vacuity tests are absent: {missing}"


def test_g4_oracle_matches_the_gate_it_copies():
    """The alias signature must be the same function the F10/F11 gates published."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import djinn_emformer_rtt_gate as gate

    import oracle

    base = torch.arange(24, dtype=torch.float32)
    tensors = {
        "a": base[:12].view(3, 4),
        "b": base[12:].view(3, 4),
        "c": base[:12].view(3, 4).t(),
        "empty": torch.empty(0),
        "own": torch.zeros(2, 2),
    }
    assert oracle.alias_signature(tensors) == gate.alias_signature(tensors)
    assert oracle.state_digest(tensors) == gate.state_digest(tensors)
    # ... and the copy is not trivially equal because both are constant
    other = dict(tensors, own=torch.ones(2, 2))
    assert oracle.state_digest(other) != oracle.state_digest(tensors)
    assert oracle.alias_signature(other)["digest"] == \
        oracle.alias_signature(tensors)["digest"], (
        "values changed but topology did not; the alias digest must not move"
    )


def test_the_refusal_classifier_separates_classes():
    import refusals

    assert refusals.classify("VersionConflict", "") == refusals.VERSION_CONFLICT
    assert refusals.classify("EpochFenced", "") == refusals.EPOCH_FENCED
    assert refusals.classify("StateTransitionCollision", "") == refusals.RECEIPT_COLLISION
    assert refusals.classify(
        "RegisteredTransitionError",
        "injected failure before publication") == refusals.INJECTED_FAILURE
    assert refusals.classify("SomethingNew", "no idea") == refusals.OTHER
    distinct = {refusals.classify(n, "") for n in
                ("VersionConflict", "EpochFenced", "BoundExceeded",
                 "IdentityMismatch", "UnsupportedState")}
    assert len(distinct) == 5, f"classifier collapses classes: {distinct}"


def test_flatten_finds_tensors_at_every_shape():
    import oracle

    value = {"a": torch.zeros(1), "b": [torch.zeros(1), {"c": torch.zeros(1)}],
             "scalar": 3, "text": "x"}
    flat = oracle.flatten(value)
    assert sorted(flat) == ["a", "b.0", "b.1.c"], flat
