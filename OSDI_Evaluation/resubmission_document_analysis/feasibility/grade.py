#!/usr/bin/env python3
"""Grading for the feasibility questions. Substring matching was too permissive.

The first version accepted any expected substring anywhere and the doc_id
anywhere, so all of these passed:

    "67 is not the answer. CITATION: slotfix"
    "An unrelated close() method. CITATION: isolation"
    "I cannot explain capture. CITATION: review"

The third is not hypothetical: the real q7 output quoted the capture *symptom*
and never gave the cause the question asked for, and was scored correct.

This grader therefore:
  * splits questions into FACTUAL (a specific value, machine-checkable) and
    EXPLANATORY (requires a reason; NOT auto-gradeable);
  * for factual questions requires the value AND the absence of negation around
    the claim, so "X is not the answer" fails;
  * parses the citation only from a trailing `CITATION: <doc_id>` line, not from
    the doc_id appearing anywhere in prose;
  * never reports an explanatory question as passed. It is emitted for manual
    review, and a manual verdict must be supplied to count it.

Eight authored questions remain CALIBRATION DATA, not a validated benchmark.
"""
from __future__ import annotations
import re

NEGATION = re.compile(
    r"\b(is not|are not|not the answer|cannot|can't|no information|"
    r"NOT_IN_DOCUMENT|does not|doesn't|unable to|unrelated|I don't)\b", re.I)
CITE_LINE = re.compile(r"^\s*CITATION:\s*([A-Za-z0-9_\-]+)\s*$", re.M)


def parse_citation(text: str):
    """The last well-formed CITATION line, or None. Prose mentions do not count."""
    found = CITE_LINE.findall(text or "")
    return found[-1] if found else None


def grade_factual(text: str, expect_any, window: int = 60):
    """Value present, and not inside a negated clause."""
    text = text or ""
    for e in expect_any:
        i = text.find(e)
        while i != -1:
            lo = max(0, i - window)
            if not NEGATION.search(text[lo:i + len(e) + window // 2]):
                return True, e
            i = text.find(e, i + 1)
    return False, None


def grade(question: dict, text: str) -> dict:
    kind = question.get("kind", "factual")
    cite = parse_citation(text)
    cite_ok = (cite == question["cite"])
    if kind == "explanatory":
        return {"kind": kind, "answer_ok": None, "matched": None,
                "cite_parsed": cite, "cite_ok": cite_ok,
                "needs_manual_review": True}
    ok, matched = grade_factual(text, question["expect_any"])
    return {"kind": kind, "answer_ok": ok, "matched": matched,
            "cite_parsed": cite, "cite_ok": cite_ok,
            "needs_manual_review": False}
