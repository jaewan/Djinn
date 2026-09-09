"""The capability manifest must stay generated, and must not conflate labels.

"Resolvable" and "certified" answer different questions. Resolvable means the
worker's PyTorch build registers the operator schema. Certified means Djinn has
measured that operator's observable behavior against native PyTorch. Merging the
two is how "measured compatibility set" would silently become "declared and
enforced subset" in prose.
"""

from __future__ import annotations

import json

import pytest
from pathlib import Path

from djinn.frontend.core.capability_manifest import (
    CapabilityClass,
    build_manifest,
    load_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/asplos/capability_manifest_v1.json"


def test_manifest_is_generated_from_the_live_torch_build():
    import torch

    manifest = build_manifest()
    assert manifest.torch_version == torch.__version__
    assert manifest.counts()["total"] > 500, (
        "The manifest enumerates registered ATen overloads; a tiny count means "
        "enumeration silently failed and the manifest would understate coverage."
    )


def test_committed_manifest_matches_this_build():
    committed = json.loads(MANIFEST.read_text())
    import torch

    assert committed["torch_version"] == torch.__version__, (
        "The committed manifest was generated against a different PyTorch build. "
        "Regenerate it with scripts/asplos_capability_manifest.py."
    )


def test_alias_and_mutation_classes_are_populated():
    """Alias and mutation are the axes a remote boundary can most easily break,
    so the manifest must actually separate them rather than lumping everything
    into EXACT_GENERIC."""
    counts = build_manifest().counts()
    assert counts.get(CapabilityClass.EXACT_WITH_MUTATION, 0) > 0
    assert counts.get(CapabilityClass.EXACT_WITH_ALIAS_TRACKING, 0) > 0


@pytest.mark.parametrize(
    "overload,expected_class",
    [
        ("aten::view.default", CapabilityClass.EXACT_WITH_ALIAS_TRACKING),
        ("aten::add_.Tensor", CapabilityClass.EXACT_WITH_MUTATION),
    ],
)
def test_alias_and_mutation_cannot_be_promoted_by_a_requested_closure(
    overload, expected_class
):
    """Names in a closure cannot certify semantics the IR cannot represent."""
    from djinn.frontend.core.capability_manifest import CapabilityLevel

    manifest = build_manifest(
        certified_names=[overload],
        differential_tested=[overload],
        application_certified=[overload],
    )
    entry = manifest.entries[overload]
    assert entry.capability_class == expected_class
    assert entry.level == CapabilityLevel.TRANSPORT_ADMISSIBLE
    assert not entry.certified
    assert "storage/view identity" in entry.admissibility_reason
    assert not manifest.admits(overload, CapabilityLevel.DIFFERENTIAL_TESTED)


def test_adapter_registration_cannot_hide_a_mutating_schema():
    manifest = build_manifest(
        adapters=["add_"], application_certified=["aten::add_.Tensor"]
    )
    assert (
        manifest.entries["aten::add_.Tensor"].capability_class
        == CapabilityClass.EXACT_WITH_MUTATION
    )


def test_certification_requires_an_exact_overload():
    """Certifying a packet would repeat the identity collapse that caused the
    original dispatch defect."""
    manifest = build_manifest(certified_names=["aten::add"])
    assert manifest.counts()["certified"] == 0, (
        "A packet-level name certified overloads it never measured."
    )

    exact = build_manifest(certified_names=["aten::add.Tensor"])
    assert exact.certified("aten::add.Tensor")
    assert not exact.certified("aten::add.Scalar")


def test_committed_manifest_certifies_nothing_yet_and_says_so():
    committed = json.loads(MANIFEST.read_text())
    assert committed["counts"]["certified"] == 0
    assert "measured compatibility set" in committed["certification_note"], (
        "The manifest must state why certified is zero, so a reader does not "
        "mistake it for an enumeration bug."
    )


def test_manifest_round_trips():
    loaded = load_manifest(MANIFEST)
    assert loaded.counts()["total"] == json.loads(MANIFEST.read_text())["counts"]["total"]


# --------------------------------------------------------------------------
# Four capability levels and strict-mode enforcement
# --------------------------------------------------------------------------

def test_levels_are_ordered_and_cumulative():
    from djinn.frontend.core.capability_manifest import CapabilityLevel

    assert CapabilityLevel.at_least(
        CapabilityLevel.APPLICATION_CERTIFIED, CapabilityLevel.RESOLVABLE
    )
    assert not CapabilityLevel.at_least(
        CapabilityLevel.RESOLVABLE, CapabilityLevel.DIFFERENTIAL_TESTED
    )


def test_untransportable_schemas_stop_at_resolvable():
    """A Generator or Storage argument has no boundary representation, so the
    operator resolves but must not be admissible."""
    from djinn.frontend.core.capability_manifest import transport_admissible

    ok, _ = transport_admissible(
        "aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor"
    )
    assert ok

    blocked, reason = transport_admissible(
        "aten::bernoulli(Tensor self, *, Generator? generator=None) -> Tensor"
    )
    assert not blocked and "Generator" in reason


def test_committed_manifest_reports_zero_tested_and_certified():
    """Levels 3 and 4 stay empty until applications are selected. A nonzero count
    here without a selected application would be an unearned claim."""
    committed = json.loads(MANIFEST.read_text())
    assert committed["level_counts"]["DIFFERENTIAL_TESTED"] == 0
    assert committed["level_counts"]["APPLICATION_CERTIFIED"] == 0
    assert committed["level_counts"]["TRANSPORT_ADMISSIBLE"] > 0
    assert committed["level_counts"]["RESOLVABLE"] > 0, (
        "Some operators must fail transport admissibility; zero would mean the "
        "check is vacuous."
    )


def test_strict_mode_refuses_below_level_and_admits_at_level():
    import torch

    from djinn.frontend.core.capability_manifest import CapabilityLevel
    from djinn.frontend.core.execution_mode import (
        OperatorNotAdmittedError,
        strict_mode,
    )
    from djinn.frontend.core.universal_dispatcher import get_universal_dispatcher

    dispatcher = get_universal_dispatcher()
    x = torch.randn(2, 2)
    manifest = build_manifest(application_certified=["aten::add.Tensor"])

    with strict_mode(manifest=manifest, level=CapabilityLevel.APPLICATION_CERTIFIED):
        assert dispatcher.dispatch("aten::add.Tensor", [x, x], {}).shape == (2, 2)
        with pytest.raises(OperatorNotAdmittedError):
            dispatcher.dispatch("aten::mul.Tensor", [x, x], {})


def test_broad_mode_is_the_default_and_is_restored():
    import torch

    from djinn.frontend.core.capability_manifest import CapabilityLevel
    from djinn.frontend.core.execution_mode import (
        ExecutionMode,
        current_mode,
        strict_mode,
    )
    from djinn.frontend.core.universal_dispatcher import get_universal_dispatcher

    dispatcher = get_universal_dispatcher()
    x = torch.randn(2, 2)
    assert current_mode() == ExecutionMode.BROAD

    with strict_mode(
        manifest=build_manifest(application_certified=["aten::add.Tensor"]),
        level=CapabilityLevel.APPLICATION_CERTIFIED,
    ):
        assert current_mode() == ExecutionMode.STRICT

    assert current_mode() == ExecutionMode.BROAD
    assert dispatcher.dispatch("aten::mul", [x, x], {}).shape == (2, 2)


def test_strict_mode_without_a_manifest_is_refused():
    """Enforcing nothing while claiming enforcement is a vacuous gate."""
    from djinn.frontend.core.execution_mode import set_manifest, strict_mode

    set_manifest(None)
    with pytest.raises(RuntimeError, match="requires a capability manifest"):
        with strict_mode():
            pass
