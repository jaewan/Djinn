"""The freeze *document* must agree with the implementation, not just the test.

`tests/test_continuation_api_frozen.py` pins the live constants, and it has been
correct at every commit. `DJINN_CONTINUATION_API_FROZEN_V1.md` is what a reviewer
actually reads, and it drifted two schema bumps behind (`v1` while the code was
at `v3`) because **nothing checked it**. The enforcing test and the enforcing
document were allowed to disagree.

Found by external review. This closes the gap that made it possible: the version
table in the freeze record is parsed and compared against the imported values.

Deliberately narrow. This does not verify prose, rationale, or completeness --
only that the three pinned identifiers in §1's table say what the code says. A
freeze record can still be wrong in ways this cannot see; it can no longer be
wrong about the numbers it pins.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from djinn.core import continuation_bundle as cb
from djinn.core.history import ReferenceModel
from djinn.core.transition_registry import TRANSITION_SCHEMA_VERSION

FREEZE_RECORD = Path(__file__).resolve().parents[1] / "DJINN_CONTINUATION_API_FROZEN_V1.md"

# `| `NAME` | `VALUE` | ... |` or `| `NAME` | VALUE | ... |`
_ROW = re.compile(r"^\|\s*`([A-Za-z_.]+)`\s*\|\s*`?([^`|]+?)`?\s*\|", re.M)


def _declared() -> dict[str, str]:
    rows = dict(_ROW.findall(FREEZE_RECORD.read_text()))
    # The table also carries a header separator and prose rows; keep the pinned three.
    return {k: v.strip() for k, v in rows.items()}


def test_the_freeze_record_exists_and_declares_the_pinned_identifiers():
    declared = _declared()
    for name in ("CONTINUATION_SCHEMA", "TRANSITION_SCHEMA_VERSION",
                 "ReferenceModel.MODEL_VERSION"):
        assert name in declared, f"{name} is no longer declared in the freeze record"


@pytest.mark.parametrize("name,live", [
    ("CONTINUATION_SCHEMA", lambda: cb.CONTINUATION_SCHEMA),
    ("TRANSITION_SCHEMA_VERSION", lambda: str(TRANSITION_SCHEMA_VERSION)),
    ("ReferenceModel.MODEL_VERSION", lambda: str(ReferenceModel.MODEL_VERSION)),
])
def test_the_freeze_record_agrees_with_the_implementation(name, live):
    """If this fails, bump the value in DJINN_CONTINUATION_API_FROZEN_V1.md *and*
    record the amendment there. The failure is the procedure working, not noise."""
    declared = _declared()[name]
    assert declared == live(), (
        f"freeze record says {name} = {declared!r}, implementation says {live()!r}. "
        "The freeze procedure requires the record to be amended in the same commit "
        "as the bump."
    )


def test_the_parser_is_not_vacuous():
    """A regex that matched nothing would make every assertion above pass."""
    declared = _declared()
    assert len(declared) >= 3, f"parsed only {len(declared)} rows; the table shape changed"
    assert declared["CONTINUATION_SCHEMA"].startswith("djinn.continuation/")
