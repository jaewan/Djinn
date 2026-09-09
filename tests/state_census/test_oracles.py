import pytest
import torch

from state_census.oracles import (
    StorageSpec,
    ViewSpec,
    build_alias_fixture,
    fixed_alias_fixture,
    plant_element_mutations,
    random_alias_fixture,
)


def test_fixed_fixture_truth_is_defined_by_specification() -> None:
    fixture = fixed_alias_fixture()

    assert fixture.unique_storage_bytes == 32 * 4 + 17 * 2
    assert fixture.alias_groups["float_storage"] == (
        "full",
        "matrix",
        "middle",
        "strided",
    )
    assert fixture.roots["middle"].storage_offset() == 5
    assert fixture.roots["matrix"].shape == (3, 4)
    assert fixture.roots["matrix"].stride() == (8, 2)


@pytest.mark.parametrize("seed", range(100))
def test_seeded_fixture_views_match_declarative_truth(seed: int) -> None:
    fixture = random_alias_fixture(seed)

    assert set(fixture.roots) == set(fixture.view_specs)
    assert sum(len(group) for group in fixture.alias_groups.values()) == len(
        fixture.roots
    )
    for name, tensor in fixture.roots.items():
        spec = fixture.view_specs[name]
        assert tensor.storage_offset() == spec.storage_offset
        assert tuple(tensor.shape) == spec.shape
        assert tuple(tensor.stride()) == spec.stride
        assert tensor.dtype == fixture.bases[spec.storage_label].dtype


def test_fixture_rejects_out_of_bounds_view() -> None:
    with pytest.raises(ValueError, match="outside storage"):
        build_alias_fixture(
            (StorageSpec("base", 8, torch.float32),),
            (ViewSpec("bad", "base", 7, (2,), (1,)),),
        )


def test_mutation_truth_covers_tensor_chunk_and_storage_granularity() -> None:
    fixture = build_alias_fixture(
        (StorageSpec("base", 40_000, torch.float32),),
        (
            ViewSpec("first", "base", 0, (100,), (1,)),
            ViewSpec("second", "base", 16_384, (100,), (1,)),
            ViewSpec("unaffected", "base", 200, (100,), (1,)),
        ),
    )

    truth = plant_element_mutations(fixture, "base", (0, 16_384, 32_768))

    assert truth.whole_storage_changed
    assert truth.changed_chunks(64 * 1024) == frozenset({0, 1, 2})
    assert truth.affected_views == frozenset({"first", "second"})


def test_empty_mutation_has_no_false_positive() -> None:
    fixture = fixed_alias_fixture()
    truth = plant_element_mutations(fixture, "float_storage", ())

    assert not truth.whole_storage_changed
    assert truth.changed_chunks(64 * 1024) == frozenset()
    assert truth.affected_views == frozenset()
