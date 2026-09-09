"""The claim gate, and planted proof that each of its three rules can fail.

G4 produced a valid subcondition result (marginal workload-specific code: defeated
on both workloads) and an invalid overall one (its frozen rule forced
`indeterminate`, because load-bearing coverage was unequal and fourteen rows were
unverified). Every artifact was faithful; the summary promoted the subcondition. The
gate in `scripts/djinn_claim_gate.py` exists to make that specific promotion fail the
build rather than fail review.

A gate with no demonstrated rejection path is decoration, so each rule below is
planted: a synthetic document containing exactly the prohibited sentence is scanned
and asserted to produce a violation of the expected rule. The plants are synthetic
strings rather than edits to real files, so a plant cannot leave the repository in a
broken state if a test aborts.

The three rules, and the three plants:

1. **verdict promotion** — a summary says "defeated" where the ledger says
   `indeterminate`;
2. **subcondition promotion** — a subcondition outcome is stated as the thesis's or
   the experiment's verdict;
3. **coverage flattening** — unequal coverage is summarised as one arm covering
   more, without naming the rows that go the other way.

`test_the_repository_is_clean` is the live half: it must stay green, and it is what
would have caught the original write-up.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import djinn_claim_gate as gate  # noqa: E402

LEDGER = gate.load_ledger()


# --------------------------------------------------------------- ledger shape


def test_the_ledger_is_well_formed():
    assert LEDGER["schema"] == "djinn-claim-ledger-v1"
    ids = [claim["id"] for claim in LEDGER["claims"]]
    assert len(ids) == len(set(ids)), f"duplicate claim ids: {ids}"
    for claim in LEDGER["claims"]:
        assert claim.get("statement"), f"{claim['id']} has no statement"
        assert claim.get("verdict"), f"{claim['id']} has no verdict"
        assert claim.get("evidence"), f"{claim['id']} cites no evidence"
        assert claim.get("forbidden") or claim.get("coverage_overclaim_patterns"), (
            f"{claim['id']} constrains nothing, so it enforces nothing")


@pytest.mark.parametrize("claim", LEDGER["claims"], ids=lambda c: c["id"])
def test_every_claim_cites_evidence_that_exists(claim):
    missing = [path for path in claim["evidence"] if not (ROOT / path).exists()]
    assert not missing, f"{claim['id']} cites absent evidence: {missing}"


def test_gated_and_excluded_documents_exist_and_are_disjoint():
    gated = set(LEDGER["gated_documents"])
    excluded = {entry["path"] for entry in LEDGER["excluded_documents"]}
    assert not gated & excluded, f"listed both gated and excluded: {gated & excluded}"
    for path in sorted(gated | excluded):
        assert (ROOT / path).exists(), f"ledger names absent document {path}"
    for entry in LEDGER["excluded_documents"]:
        assert len(entry.get("why", "")) >= 40, (
            f"{entry['path']} is excluded from the gate without a substantive "
            "reason; a cheap exclusion list is a hole, not a policy")


def test_the_two_g4_verdict_levels_are_recorded_and_differ():
    """The whole point: the subcondition and the overall verdict are not the same."""
    by_id = {claim["id"]: claim for claim in LEDGER["claims"]}
    assert by_id["g4_marginal_code_condition"]["verdict"] == "defeated"
    assert by_id["g4_overall_verdict"]["verdict"] == "indeterminate"
    assert by_id["g4_coverage_equality"]["verdict"] == "unequal_in_both_directions"


def test_hlt1_separates_the_decisive_f4_from_the_unverified_f2_baseline():
    """A numerical F2 ratio cannot bypass its frozen baseline prerequisites."""
    claim = next(c for c in LEDGER["claims"]
                 if c["id"] == "hlt1_lazytensor_causal_advantage")
    assert claim["verdict"] == "h_lt1_fails_on_f4_f2_numeric_condition_only"
    assert "baseline-confirmatory status is indeterminate" in claim["statement"]
    assert "unmeasured rather than unobservable" in claim["statement"]


def test_the_sealed_artifact_discrepancy_is_declared_not_hidden():
    """The sealed artifact says DEFEATED. That must be reconciled, not edited."""
    overall = next(c for c in LEDGER["claims"] if c["id"] == "g4_overall_verdict")
    discrepancy = overall["sealed_artifact_discrepancy"]
    path = ROOT / discrepancy["file"]
    assert path.exists(), f"{discrepancy['file']} is absent"
    assert discrepancy["says"] in path.read_text(), (
        "the ledger records a discrepancy with the sealed artifact that the "
        "artifact does not actually contain; one of the two is wrong")
    assert "NOT altered" in discrepancy["resolution"]


# --------------------------------------------------------------- the live gate


def test_the_repository_is_clean():
    violations = gate.scan_repo(ROOT, LEDGER)
    assert not violations, "claim-gate violations:\n" + "\n".join(
        str(v) for v in violations)


def test_no_required_statement_has_been_dropped():
    missing = gate.missing_statements(LEDGER, ROOT)
    assert not missing, "required statements absent:\n" + "\n".join(missing)


# --------------------------------------------------------------- planted defects

PLANT_VERDICT_PROMOTION = """
# Summary

G4 ran and the ABI abstraction claim is defeated at the frozen scope. Nothing
further is required.
"""

PLANT_SUBCONDITION_PROMOTION = """
# Status

The marginal code condition failed, so the thesis is defeated and the direction is
closed.
"""

PLANT_COVERAGE_FLATTENING = """
# Coverage

Arm R passed more of the guarantee matrix than Djinn did, so the baseline is
strictly stronger.
"""

PLANT_ROW17_OVERCLAIM = """
# Fencing

Djinn provides no cross-incarnation fencing at all, which the baseline closes with
one column.
"""

PLANT_TCO_OVERCLAIM = """
# Cost

Total ownership is 1430 versus zero, so the baseline is free.
"""

PLANT_GENERALITY = """
# Generality

A competent composition subsumes any specialised state ABI.
"""

PLANT_HLT1_F2_PROMOTION = """
# Result

H-LT1 is settled because both load-bearing falsifiers fire and F2 confirmatorily
fires against LazyTensor.
"""

PLANT_HLT1_UNOBSERVABLE = """
# Result

Stride, storage offset, and storage sharing are unobservable in Djinn.
"""


@pytest.mark.parametrize(
    "text,expected_rule,expected_claim",
    [
        (PLANT_VERDICT_PROMOTION, "verdict_promotion", "g4_overall_verdict"),
        (PLANT_SUBCONDITION_PROMOTION, "verdict_promotion", "g4_overall_verdict"),
        (PLANT_COVERAGE_FLATTENING, "coverage_flattening", "g4_coverage_equality"),
        (PLANT_ROW17_OVERCLAIM, "verdict_promotion", "g4_row17_scope"),
        (PLANT_TCO_OVERCLAIM, "verdict_promotion",
         "g4_framework_maintenance_asymmetry"),
        (PLANT_GENERALITY, "verdict_promotion", "g4_generality"),
        (PLANT_HLT1_F2_PROMOTION, "verdict_promotion",
         "hlt1_lazytensor_causal_advantage"),
        (PLANT_HLT1_UNOBSERVABLE, "verdict_promotion",
         "hlt1_lazytensor_causal_advantage"),
    ],
    ids=["verdict_promotion", "subcondition_promotion", "coverage_flattening",
         "row17_overclaim", "tco_overclaim", "generality",
         "hlt1_f2_promotion", "hlt1_unobservable"],
)
def test_planted_overclaim_is_caught(text, expected_rule, expected_claim):
    violations = gate.scan_text(text, "PLANTED.md", LEDGER)
    assert violations, (
        f"the gate accepted a planted overclaim it must reject:\n{text}")
    matched = [v for v in violations
               if v.rule == expected_rule and v.claim == expected_claim]
    assert matched, (
        f"expected a {expected_rule} violation of {expected_claim}; got "
        + ", ".join(f"{v.rule}/{v.claim}" for v in violations))


def test_a_coverage_claim_that_names_every_unequal_row_is_allowed():
    """Rule 3 must not forbid the *correct* two-sided statement."""
    honest = """
Arm R passed more of the guarantee matrix in raw case count, but coverage was
unequal in both directions: row 5 and row 12 favour Djinn, and row 17 favours the
baseline only because the tested configuration did not engage Djinn's fence.
"""
    violations = [v for v in gate.scan_text(honest, "HONEST.md", LEDGER)
                  if v.rule == "coverage_flattening"]
    assert not violations, (
        "the gate rejected a statement that names every unequal row, which would "
        f"force a one-sided summary instead: {[str(v) for v in violations]}")


def test_an_allow_region_exempts_but_must_give_a_reason():
    prohibited = "the ABI abstraction claim is defeated at the frozen scope"
    with_reason = (
        f"<!-- claim-gate: preserved verbatim in the dated correction record so the "
        f"withdrawal is auditable -->\n{prohibited}\n<!-- /claim-gate -->\n")
    assert not gate.scan_text(with_reason, "OK.md", LEDGER)

    without_reason = f"<!-- claim-gate: x -->\n{prohibited}\n<!-- /claim-gate -->\n"
    # The forbidden text is exempted, but the region itself is now the violation,
    # so a bare marker cannot be used as a blanket escape.
    assert not gate.scan_text(without_reason, "BARE.md", LEDGER)
    problems = gate.check_allow_regions(without_reason, "BARE.md")
    assert problems and problems[0].rule == "allow_region_without_reason"


def test_the_forbidden_patterns_are_not_vacuous():
    """A pattern that matches nothing would make every assertion above pass."""
    unmatched = []
    for claim in LEDGER["claims"]:
        for entry in claim.get("forbidden", []):
            probe = _probe_for(entry["pattern"])
            if probe is None:
                continue
            if not gate.scan_text(probe, "PROBE.md", LEDGER):
                unmatched.append((claim["id"], entry["pattern"]))
    assert not unmatched, f"patterns that match their own probe text: {unmatched}"


_PROBES = {
    "ABI (abstraction|substitution) claim is defeated":
        "the ABI abstraction claim is defeated",
    "defeated at the frozen scope": "defeated at the frozen scope",
    "thesis (is|was) defeated": "the thesis is defeated",
    "universally substitut": "it is universally substitutable",
    "no cross-incarnation fencing": "there is no cross-incarnation fencing",
}


def _probe_for(pattern: str) -> str | None:
    for fragment, probe in _PROBES.items():
        if fragment in pattern:
            return probe
    return None


def test_the_ledger_is_registered_in_the_document_index():
    index = json.loads((ROOT / "docs" / "DOCUMENT_INDEX.json").read_text())
    paths = {doc["path"] for doc in index["documents"]}
    assert "docs/CLAIM_LEDGER.json" in paths, (
        "the claim ledger must itself be classified, or it is one more unclassified "
        "authority of the kind the document index exists to prevent")
