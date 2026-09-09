"""Every path a current memo cites must exist.

Four claim errors in two days all had the same shape: an artifact honestly recorded
what was run, and the prose drew a stronger inference than it supported. The
evidence discipline does not run on prose -- sealed manifests, frozen protocols and
oracles all check *artifacts* -- so the summarisation layer is ungated, and it is
the layer that keeps failing.

**Not** because artifacts are intrinsically correct. This repository contains a
compromised Phase B harness, superseded artifacts, paths explicitly marked invalid
or in-progress, adapters that destroyed the state they were meant to carry, and
protocols that did not answer the question later asked of them. The distinction is
narrower: in these four cases the record was faithful and the *inference* was not.
Claiming artifacts are never wrong would be the same overreach this file exists to
catch.

This is the narrowest useful gate on it: a memo that cites a file, script, test or
artifact directory must cite one that exists. It cannot check whether a sentence
is *true*, but it does catch the mechanical half -- stale references, renamed
harnesses, artifact directories that were described but never sealed, and citations
to work that was planned and never done.

`GATED` is the set of documents held to this. It is deliberately a list rather than
a glob: historical memos are part of the scientific record and may legitimately
cite paths that no longer exist, and rewriting them to satisfy a linter would be
exactly the silent-rewriting the reconciliation plan forbids. New current memos
should be added here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

GATED = [
    "DJINN_THESIS_EVALUATION_20260817.md",
    "DJINN_G4_RAY_SUBSTITUTION_RESULTS.md",
    "experiments/djinn_post_g4_direction_screen_v1.md",
    "experiments/djinn_phase1_census_v1.md",
    "DJINN_PARKING_VALUE_SCREEN.md",
    "DJINN_ADAPTER_COST_RESULTS_V1.md",
    "DJINN_CONTINUATION_API_FROZEN_V1.md",
    "DJINN_STORYLINE_RECONCILIATION_20260817.md",
    "DJINN_DESIGN_AND_RESEARCH_PLAN.md",
    "DJINN_INFRASTRUCTURE_INTEGRATION_DECISION_20260816.md",
    "ASPLOS_PAPER_SKELETON.md",
    "ASPLOS_A40_STOP_GO_20260813.md",
    "DJINN_GPU_DISAGGREGATION_RESEARCH_NEXT_SESSION_20260817.md",
    "experiments/asplos_lazytensor_alias_mutation_root_cause_v1.md",
    "experiments/asplos_post_hlt1_osdi_mechanism_audit_v1.md",
    "experiments/asplos_tensor_process_contract_r1_v0.md",
    "experiments/asplos_tensor_process_r2_action_selection_v1.md",
    "experiments/asplos_tensor_process_r2_action_selection_v2.md",
    "experiments/asplos_r2_residency_population_results_v1.md",
    "experiments/asplos_r2_residency_population_protocol_v2.md",
    "experiments/asplos_r2_residency_population_protocol_v2_1.md",
    "experiments/asplos_r2_residency_population_results_v2.md",
    "experiments/asplos_r2_operator_evidence_protocol_v1.md",
    "experiments/asplos_r2_operator_evidence_results_v1.md",
    "experiments/asplos_r2_operator_interview_protocol_v1.md",
    "experiments/asplos_r2_operator_evidence_reopening_protocol_v2.md",
    "experiments/asplos_r2_operator_evidence_reopening_results_v2.md",
    "experiments/asplos_r2_semantic_differential_protocol_v1.md",
    "experiments/asplos_r2_semantic_differential_results_v1.md",
    "experiments/asplos_r2_semantic_differential_protocol_v1_1.md",
    "experiments/asplos_r2_semantic_differential_results_v1_1.md",
    "experiments/asplos_semantic_effect_batching_protocol_v1.md",
    "experiments/asplos_semantic_effect_batching_protocol_v1_1.md",
    "experiments/asplos_semantic_effect_batching_results_v1_1.md",
    "experiments/asplos_public_trace_controlled_deployment_plan_v1.md",
    "experiments/asplos_gentd26_path2_opportunity_protocol_v1.md",
    "experiments/asplos_gentd26_path2_opportunity_results_v1.md",
    "experiments/asplos_osdi_salvage_inventory_schema_v1.md",
    "experiments/asplos_osdi_salvage_inventory_v1.md",
    "experiments/asplos_tensor_process_effect_opportunity_census_results_v1.md",
]

# Backticked things that look like repo paths: a directory prefix we own, or a
# bare .md/.py filename at the top level.
_CITATION = re.compile(
    r"`((?:artifacts/|scripts/|djinn/|tests/|docs/|experiments/)[\w./-]+"
    r"|[A-Z0-9_]+\.md)`"
)

# Paths a memo names on purpose while asserting they do NOT exist, or that name a
# thing rather than a file. Each needs a reason.
ALLOWED_ABSENT = {
    # All three are NSDI planning documents named by the reconciliation plan and
    # the design plan as work to be done. They are cited as targets, not sources.
    "NSDI_SUBMISSION_PLAN.md",
    "NSDI_INTEGRATION_SESSION_PROMPT.md",
    "NSDI_NEXT_SESSION.md",
}


def _citations(rel: str) -> set[str]:
    text = (ROOT / rel).read_text()
    # Drop fenced code blocks: they contain commands and illustrative paths.
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return set(_CITATION.findall(text))


@pytest.mark.parametrize("rel", GATED)
def test_every_cited_path_exists(rel):
    doc = ROOT / rel
    assert doc.exists(), f"gated memo {rel} does not itself exist"

    missing = sorted(
        c for c in _citations(rel)
        if c not in ALLOWED_ABSENT and not (ROOT / c).exists()
    )
    assert not missing, (
        f"{rel} cites paths that do not exist: {missing}. Either fix the citation, "
        f"produce the artifact, or add it to ALLOWED_ABSENT with a reason."
    )


@pytest.mark.parametrize("rel", GATED)
def test_no_unresolved_todo_citations(rel):
    """`%TODO` in a citation position means a claim with no source attached.

    A memo may legitimately *discuss* the existence of `%TODO` citations elsewhere.
    Inline code spans are therefore stripped first, so `` `%TODO` `` as a quoted
    token does not trip the gate while a bare one in running prose does.
    """
    text = re.sub(r"`[^`]*`", "", (ROOT / rel).read_text())
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    hits = [l.strip() for l in text.splitlines() if "%TODO" in l]
    assert not hits, f"{rel} has unresolved %TODO citations: {hits}"


# --- supersession, driven by the document index ---------------------------------
#
# A repo-wide survey when this file was written found 420 citations across 61
# top-level memos with only 4 unresolvable, three of them planning documents named
# but never written. **Citation hygiene was already good**, so the gate above
# guards a failure mode that was not actually occurring.
#
# The error that did occur was reading `DIRECTION_MEMO.md` as current when two
# later documents supersede it. That is mechanically preventable, and the fix is
# one machine-readable index rather than a hardcoded pair list here: external
# review asked for canonical / historical / superseded / evidence_only, and the
# checks below are driven by it so the index cannot drift from the enforcement.

INDEX_PATH = ROOT / "docs" / "DOCUMENT_INDEX.json"
_VALID_STATUS = {"canonical", "historical", "superseded", "evidence_only"}
_BANNER_WORDS = ("supersede", "superseded", "SUPERSEDED")


def _index() -> list[dict]:
    return json.loads(INDEX_PATH.read_text())["documents"]


def test_the_index_is_well_formed_and_every_listed_document_exists():
    docs = _index()
    assert docs, "the document index is empty"
    seen = set()
    for d in docs:
        assert d["status"] in _VALID_STATUS, f"{d['path']}: bad status {d['status']!r}"
        assert d["path"] not in seen, f"{d['path']} listed twice"
        seen.add(d["path"])
        assert (ROOT / d["path"]).exists(), f"index lists absent document {d['path']}"
        assert d.get("role"), f"{d['path']} has no role"


def test_every_gated_memo_is_in_the_index():
    """A document strict enough to gate is a document worth classifying."""
    listed = {d["path"] for d in _index()}
    missing = sorted(set(GATED) - listed)
    assert not missing, f"gated but unclassified in the document index: {missing}"


@pytest.mark.parametrize("doc", [d for d in _index() if d["status"] == "superseded"],
                         ids=lambda d: d["path"])
def test_superseded_documents_say_so_up_front(doc):
    """The banner must be near the top and must name the successor.

    'Near the top' is the point: a note in section 12 does not stop someone
    reading section 2 and acting on it -- which is exactly what happened.
    """
    successor = doc.get("superseded_by")
    assert successor, f"{doc['path']} is superseded but names no successor"
    assert (ROOT / successor).exists(), f"named successor {successor} is absent"

    head = "\n".join((ROOT / doc["path"]).read_text().splitlines()[:30])
    assert any(w in head for w in _BANNER_WORDS), (
        f"{doc['path']} is superseded by {successor} but says nothing in its "
        "first 30 lines"
    )
    assert successor in head, (
        f"{doc['path']}'s banner does not name {successor}, so a reader is told "
        "the document is stale without being told what replaced it"
    )


def test_the_citation_regex_is_not_vacuous():
    """A regex matching nothing would make every assertion above pass."""
    found = _citations("DJINN_THESIS_EVALUATION_20260817.md")
    assert len(found) >= 5, f"parsed only {len(found)} citations; the pattern broke"
    assert any(c.startswith("djinn/") for c in found), "no source-path citations parsed"


def test_asplos_execution_order_is_synchronized_across_canonical_documents():
    """The plan, paper firewall and takeover prompt must name the same next gate.

    This is intentionally structural rather than an attempt to prove the research
    thesis. It prevents an older prompt from restarting workload or performance work
    while the canonical plan authorizes only the next prospective gates.
    """
    plan = (ROOT / "DJINN_DESIGN_AND_RESEARCH_PLAN.md").read_text()
    paper = (ROOT / "ASPLOS_PAPER_SKELETON.md").read_text()
    prompt = (
        ROOT / "DJINN_GPU_DISAGGREGATION_RESEARCH_NEXT_SESSION_20260817.md"
    ).read_text()

    assert "ASPLOS Reviewer #2 execution override" in plan
    for gate in range(8):
        assert f"**R{gate} —" in plan, f"canonical plan lost R{gate}"
    assert "`INDETERMINATE_S_EVIDENCE`" in plan
    assert "`INDETERMINATE_P`" in plan
    assert "Q1=0, Q2=12 and Q3=0" in plan
    assert "yielding `PASS_O_PHASE`" in plan
    assert "R3--R6 remain unauthorized" in plan

    assert "Reviewer #2 authorization gate" in paper
    assert "R0–R7 program" in paper
    assert "R2 v1\nselected no action" in paper
    assert "12/18 public" in paper
    assert "current result is `PASS_O_PHASE`" in paper
    assert "This authorizes S" in paper
    assert "`INDETERMINATE_S_EVIDENCE`" in paper
    assert "No positive ASPLOS manuscript" in paper

    assert "2026-08-20 execution override" in prompt
    assert "corrected v2 population screen passes P" in prompt
    assert "returns `PASS_O_PHASE`" in prompt
    assert "semantic gate S result is" in prompt
    assert "`INDETERMINATE_S_EVIDENCE`" in prompt
    assert "R3–R6 remain unauthorized" in prompt
    assert "Do not repair the ring or start R3" in prompt
