"""Guards for the narrowed inferred-lifecycle claim.

`ASPLOS_PAPER_SKELETON.md` section A1.1a answers OSDI concerns A1, C1 and D1 by
withdrawing the claim that Djinn infers lifecycle correctly. The withdrawal is
backed by a static reachability audit plus a dynamic probe at the sealed-A40
entry point, and the permitted sentence is bounded by what those two establish.

These tests keep the static half honest. Three plants are included, one per
reachability fact, and each is dry-run in its own test so a passing audit can
never be vacuous. The third plant specifically covers the ``DjinnServer.executor``
path that the first version of this audit missed.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from asplos_inferred_lifecycle_audit import audit  # noqa: E402


def test_static_reachability_holds_on_the_live_tree():
    result = audit(ROOT)
    assert result["R1_getrefcount_call_sites"] == [], (
        "sys.getrefcount reappeared under djinn/. OSDI Rule 2 used a Python "
        "reference count as proof of persistence; reintroducing it reopens "
        "reviewer concern D1."
    )
    assert result["R2_lifetime_table_reader_call_sites"] == [], (
        "The SRG-derived lifetime table acquired a reader. It is now capable of "
        "changing an eviction decision and must be evaluated as a real "
        "mechanism with its own baseline."
    )
    assert result["R3_operation_callback_invocations"] == [], (
        "transport._operation_callback is now invoked, which makes "
        "OptimizationExecutor.execute and SRGFusionCompiler.fuse_subgraph "
        "reachable. Re-run the dynamic probe before repeating any inertness "
        "statement."
    )
    assert result["ok"] is True, result["failures"]


def test_the_live_srg_call_site_is_reported_not_hidden():
    """R4 must stay visible: build_srg_view really does run on the worker."""
    result = audit(ROOT)
    assert result["R4_build_srg_view_call_sites"], (
        "build_srg_view lost its call site. If the dead SRG view was removed "
        "from the prefill path, that changes measured latency and requires a "
        "fresh sealed run plus an update to A1.1a."
    )


def _copy_tree(tmp_path: Path) -> Path:
    shutil.copytree(
        ROOT / "djinn", tmp_path / "djinn", ignore=shutil.ignore_patterns("__pycache__")
    )
    return tmp_path


@pytest.mark.parametrize("plant", ["refcount", "lifetime_reader", "server_executor_path"])
def test_audit_catches_each_planted_defect(tmp_path, plant):
    repo = _copy_tree(tmp_path)

    if plant == "refcount":
        target = repo / "djinn/server/server_state.py"
        target.write_text(
            "import sys\n"
            + target.read_text()
            + "\n\ndef _planted():\n    return sys.getrefcount(object())\n"
        )
    elif plant == "lifetime_reader":
        target = repo / "djinn/server/hybrid_executor.py"
        text = target.read_text()
        anchor = "self.phase_executor.lifetime_evictor.analyze_graph_lifetimes(srg_nodes, srg_edges)"
        assert anchor in text, "plant anchor moved; re-derive the audited call site"
        # Indentation comes FROM the anchor line, never hard-coded. When the
        # file was reindented (28 -> 32 spaces) a fixed-indent plant landed in
        # the enclosing block instead of beside the call it was meant to shadow,
        # so the audit was never challenged and the test reported the audit
        # clean. A mutation test whose mutation misses is worse than no test.
        line = next(l for l in text.splitlines() if anchor in l)
        indent = line[:len(line) - len(line.lstrip())]
        planted = (indent + "_v = self.phase_executor.lifetime_evictor"
                            ".get_tensors_to_evict_after_node('n0')")
        target.write_text(text.replace(anchor, anchor + "\n" + planted))
        # The plant must parse, and must sit at the same depth as the call it
        # shadows -- otherwise "not detected" means "not planted".
        import ast as _ast
        _ast.parse(target.read_text())
        assert planted in target.read_text()
    else:
        # The path the first audit missed: make the operation-request handler --
        # the sole caller of OptimizationExecutor.execute, and hence of
        # SRGFusionCompiler.fuse_subgraph -- actually reachable.
        target = repo / "djinn/server/server.py"
        text = target.read_text()
        anchor = "self.transport._operation_callback = self._handle_operation_request"
        assert anchor in text, "plant anchor moved; re-derive the callback binding"
        target.write_text(
            text.replace(
                anchor,
                anchor
                + "\n            await self.transport._operation_callback('planted', None, {})",
            )
        )

    result = audit(repo)
    assert result["ok"] is False, f"planted {plant} was not detected"
    assert result["failures"], f"planted {plant} produced no failure message"
