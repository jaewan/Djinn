import pytest
import torch

from state_census.audit import (
    AliasView,
    ComparisonPolicy,
    ReplayObservation,
    ReplayVerdict,
    compare_replay_observations,
)


COMPONENTS = (
    "outputs",
    "exported_state",
    "rng_state",
    "side_effects",
    "alias_signature",
)


def _alias(group=0, offset=0):
    return (
        AliasView(
            root_path="hidden",
            alias_group=group,
            storage_offset_elements=offset,
            shape=(1,),
            stride=(1,),
        ),
    )


def _observation(**changes):
    values = {
        "completed": True,
        "outputs": {"prediction": torch.tensor([1.0, 2.0])},
        "exported_state": {"step": 2, "hidden": torch.tensor([3.0])},
        "rng_state": torch.tensor([1, 2, 3], dtype=torch.uint8),
        "side_effects": ("write:result",),
        "alias_signature": _alias(),
        "declared_components": COMPONENTS,
        "exception_type": None,
    }
    values.update(changes)
    return ReplayObservation(**values)


def test_replay_equivalence_requires_native_checkpoint_control_and_intervention() -> None:
    result = compare_replay_observations(_observation(), _observation(), _observation())
    assert result.verdict is ReplayVerdict.EQUIVALENT
    assert result.control_valid


def test_two_identically_broken_checkpoint_restores_cannot_certify_equivalence() -> None:
    native = _observation(exported_state={"step": 2})
    broken = _observation(exported_state={"step": 1})
    result = compare_replay_observations(native, broken, broken)

    assert result.verdict is ReplayVerdict.INCONCLUSIVE
    assert not result.control_valid
    assert result.divergence_components == ("checkpoint_control:exported_state",)


def test_output_match_does_not_hide_other_surface_divergence() -> None:
    control = _observation()
    intervention = _observation(
        exported_state={"step": 3, "hidden": torch.tensor([3.0])},
        rng_state=torch.tensor([9, 9, 9], dtype=torch.uint8),
        side_effects=("write:different",),
        alias_signature=_alias(offset=1),
    )
    result = compare_replay_observations(control, control, intervention)

    assert result.verdict is ReplayVerdict.DIFFERENT
    assert result.divergence_components == (
        "exported_state",
        "rng_state",
        "side_effects",
        "alias_signature",
    )


def test_tensor_tolerance_is_explicit_and_frozen_per_adapter() -> None:
    native = _observation()
    intervention = _observation(outputs={"prediction": torch.tensor([1.0, 2.001])})

    strict = compare_replay_observations(
        native,
        native,
        intervention,
        ComparisonPolicy(float_rtol=0, float_atol=1e-5),
    )
    relaxed = compare_replay_observations(
        native,
        native,
        intervention,
        ComparisonPolicy(float_rtol=0, float_atol=0.01),
    )

    assert strict.verdict is ReplayVerdict.DIFFERENT
    assert relaxed.verdict is ReplayVerdict.EQUIVALENT


def test_persistent_state_is_exact_unless_explicitly_overridden() -> None:
    native = _observation()
    changed = _observation(
        exported_state={"step": 2, "hidden": torch.tensor([3.000001])}
    )

    default = compare_replay_observations(native, native, changed)
    explicitly_tolerant = compare_replay_observations(
        native,
        native,
        changed,
        ComparisonPolicy(tolerant_components=("exported_state", "outputs")),
    )

    assert default.verdict is ReplayVerdict.DIFFERENT
    assert explicitly_tolerant.verdict is ReplayVerdict.EQUIVALENT
    assert len(ComparisonPolicy().canonical_sha256) == 64


def test_failed_native_or_control_invalidates_trial() -> None:
    failed = _observation(completed=False, exception_type="RuntimeError")
    assert compare_replay_observations(failed, _observation(), _observation()).verdict is ReplayVerdict.INCONCLUSIVE
    assert compare_replay_observations(_observation(), failed, _observation()).verdict is ReplayVerdict.INCONCLUSIVE


def test_failed_intervention_is_execution_error() -> None:
    failed = _observation(completed=False, exception_type="RuntimeError")
    result = compare_replay_observations(_observation(), _observation(), failed)
    assert result.verdict is ReplayVerdict.EXECUTION_ERROR


def test_deep_replay_rejects_adapter_selected_surface_subset() -> None:
    with pytest.raises(ValueError, match="all five"):
        _observation(declared_components=("outputs",))


@pytest.mark.parametrize("value", (float("nan"), float("inf"), -1.0, "loose"))
def test_comparison_policy_rejects_invalid_tolerance(value) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        ComparisonPolicy(float_atol=value)
