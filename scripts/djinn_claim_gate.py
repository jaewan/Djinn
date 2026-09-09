"""Enforce `docs/CLAIM_LEDGER.json` against the canonical prose.

The failure mode this exists for is specific and has already happened once: a
validly measured **subcondition** (G4's marginal workload-specific code, defeated on
both workloads) was written up as an overall protocol-valid **defeat**, which the
frozen rule did not permit because load-bearing coverage was unequal and fourteen
rows were unverified. Every artifact was faithful; the summary was not.

Three rules, matching the three ways that failure can recur:

1. **verdict promotion** — a gated document states an overall defeat while the
   ledger records the overall verdict as `indeterminate`;
2. **subcondition promotion** — a subcondition's outcome is stated as the
   experiment's or the thesis's verdict;
3. **coverage flattening** — unequal coverage is summarised as equal, or as one arm
   covering more, without naming the rows on which it was unequal in each direction.

Rules 1 and 2 are expressed as `forbidden` patterns on the claims; rule 3 is the
`coverage_overclaim_patterns` plus `required_context` check, because the sentence is
only wrong when it omits the other side.

**Allow regions** exist so a correction record can preserve a withdrawn claim
verbatim: text between `<!-- claim-gate: <reason> -->` and `<!-- /claim-gate -->` is
exempt, and the reason must be substantive. Without them the only way to satisfy the
gate would be to delete the history of the mistake, which is the opposite of the
point.

Run standalone for a report; `tests/test_claim_ledger_gate.py` fails the build.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = ROOT / "docs" / "CLAIM_LEDGER.json"

_ALLOW_OPEN = re.compile(r"<!--\s*claim-gate:\s*(?P<reason>.*?)-->", re.S)
_ALLOW_CLOSE = "<!-- /claim-gate -->"
MIN_REASON = 20


@dataclass(frozen=True)
class Violation:
    document: str
    rule: str
    claim: str
    pattern: str
    why: str
    excerpt: str

    def __str__(self) -> str:
        return (f"{self.document}: [{self.rule}/{self.claim}] {self.why}\n"
                f"    matched {self.pattern!r} in: {self.excerpt}")


def load_ledger(path: Path | None = None) -> dict:
    return json.loads((path or LEDGER_PATH).read_text())


def allow_regions(text: str) -> list[tuple[int, int, str]]:
    """(start, end, reason) for each allow region, by byte offset in `text`."""
    regions: list[tuple[int, int, str]] = []
    for match in _ALLOW_OPEN.finditer(text):
        close = text.find(_ALLOW_CLOSE, match.end())
        end = len(text) if close == -1 else close + len(_ALLOW_CLOSE)
        regions.append((match.start(), end, match.group("reason").strip()))
    return regions


def _in_allowed(position: int, regions: Iterable[tuple[int, int, str]]) -> bool:
    return any(start <= position < end for start, end, _ in regions)


def _excerpt(text: str, position: int, width: int = 110) -> str:
    line_start = text.rfind("\n", 0, position) + 1
    line_end = text.find("\n", position)
    line = text[line_start: len(text) if line_end == -1 else line_end]
    return line.strip()[:width]


def _paragraph(text: str, position: int) -> str:
    start = text.rfind("\n\n", 0, position)
    start = 0 if start == -1 else start + 2
    end = text.find("\n\n", position)
    return text[start: len(text) if end == -1 else end]


def scan_text(text: str, document: str, ledger: dict) -> list[Violation]:
    """Every violation in one document's text. Pure; no filesystem access."""
    regions = allow_regions(text)
    violations: list[Violation] = []

    for claim in ledger["claims"]:
        rule = ("subcondition_promotion" if claim.get("level") == "subcondition"
                else "verdict_promotion")
        for entry in claim.get("forbidden", []):
            pattern = re.compile(entry["pattern"])
            for match in pattern.finditer(text):
                if _in_allowed(match.start(), regions):
                    continue
                violations.append(Violation(
                    document, rule, claim["id"], entry["pattern"], entry["why"],
                    _excerpt(text, match.start())))

        # rule 3: a coverage claim must name every unequal row, in both directions
        needed = [c.lower() for c in claim.get("required_context", [])]
        for raw in claim.get("coverage_overclaim_patterns", []):
            for match in re.compile(raw).finditer(text):
                if _in_allowed(match.start(), regions):
                    continue
                paragraph = _paragraph(text, match.start()).lower()
                missing = [c for c in needed if c not in paragraph]
                if missing:
                    violations.append(Violation(
                        document, "coverage_flattening", claim["id"], raw,
                        f"{claim['required_context_why']} Missing here: {missing}",
                        _excerpt(text, match.start())))
    return violations


def check_allow_regions(text: str, document: str) -> list[Violation]:
    """An allow region without a real reason is a blanket exemption."""
    problems = []
    for start, _end, reason in allow_regions(text):
        if len(reason) < MIN_REASON:
            problems.append(Violation(
                document, "allow_region_without_reason", "-", "<!-- claim-gate -->",
                f"an allow region must give a reason of at least {MIN_REASON} "
                f"characters; got {reason!r}", _excerpt(text, start)))
    return problems


def missing_statements(ledger: dict, root: Path = ROOT) -> list[str]:
    """Required phrasings that are absent, i.e. a correction silently dropped."""
    missing = []
    for claim in ledger["claims"]:
        for requirement in claim.get("must_appear", []):
            document = requirement["document"]
            path = root / document
            if not path.exists():
                missing.append(f"{document}: gated document is absent")
                continue
            text = path.read_text()
            if not any(option.lower() in text.lower()
                       for option in requirement["any_of"]):
                missing.append(
                    f"{document}: none of {requirement['any_of']} appears -- "
                    f"{requirement['why']} (claim {claim['id']})")
    return missing


def scan_repo(root: Path = ROOT, ledger: dict | None = None) -> list[Violation]:
    ledger = ledger or load_ledger()
    violations: list[Violation] = []
    for document in ledger["gated_documents"]:
        path = root / document
        if not path.exists():
            continue
        text = path.read_text()
        violations += scan_text(text, document, ledger)
        violations += check_allow_regions(text, document)
    return violations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    args = parser.parse_args()
    ledger = load_ledger(args.ledger)
    violations = scan_repo(ROOT, ledger)
    missing = missing_statements(ledger)
    for violation in violations:
        print(violation)
    for item in missing:
        print(f"MISSING REQUIRED STATEMENT -- {item}")
    total = len(violations) + len(missing)
    print(f"\n{total} problem(s) across {len(ledger['gated_documents'])} gated "
          f"documents and {len(ledger['claims'])} claims")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
