"""Independent fixture construction for storage and view accounting tests.

The expected alias groups and byte totals in this module come from declarative
fixture specifications.  They deliberately do not inspect PyTorch storage
tokens, pointers, or collector output, so a collector cannot validate itself by
repeating the same identity calculation in its test oracle.
"""

from dataclasses import dataclass
import random
from types import MappingProxyType
from typing import Dict, FrozenSet, Mapping, Sequence, Tuple

import torch


_DTYPE_BYTES = {
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
}


@dataclass(frozen=True)
class StorageSpec:
    """A storage whose identity and extent are known by construction."""

    label: str
    numel: int
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("storage label must be non-empty")
        if self.numel <= 0:
            raise ValueError("storage numel must be positive")
        if self.dtype not in _DTYPE_BYTES:
            raise ValueError("fixture dtype has no independent byte-width rule")

    @property
    def nbytes(self) -> int:
        return self.numel * _DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class ViewSpec:
    """A non-negative-stride tensor view into a declared storage."""

    name: str
    storage_label: str
    storage_offset: int
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.storage_label:
            raise ValueError("view name and storage label must be non-empty")
        if self.storage_offset < 0:
            raise ValueError("storage offset must be non-negative")
        if not self.shape or len(self.shape) != len(self.stride):
            raise ValueError("shape and stride must be non-empty and have equal rank")
        if any(d <= 0 for d in self.shape):
            raise ValueError("fixture dimensions must be positive")
        if any(s < 0 for s in self.stride):
            raise ValueError("fixture strides must be non-negative")


@dataclass(frozen=True)
class AliasFixture:
    """Built tensors plus an identity oracle that is independent of the collector."""

    roots: Mapping[str, torch.Tensor]
    bases: Mapping[str, torch.Tensor]
    storage_bytes: Mapping[str, int]
    view_to_storage: Mapping[str, str]
    view_specs: Mapping[str, ViewSpec]

    @property
    def unique_storage_bytes(self) -> int:
        return sum(self.storage_bytes.values())

    @property
    def alias_groups(self) -> Mapping[str, Tuple[str, ...]]:
        groups: Dict[str, list] = {label: [] for label in self.storage_bytes}
        for view_name, storage_label in self.view_to_storage.items():
            groups[storage_label].append(view_name)
        return MappingProxyType(
            {label: tuple(sorted(names)) for label, names in groups.items()}
        )


@dataclass(frozen=True)
class MutationTruth:
    """Expected mutation effects derived from explicitly planted element writes."""

    storage_label: str
    element_indices: FrozenSet[int]
    element_size: int
    affected_views: FrozenSet[str]

    @property
    def whole_storage_changed(self) -> bool:
        return bool(self.element_indices)

    def changed_chunks(self, chunk_bytes: int) -> FrozenSet[int]:
        if chunk_bytes <= 0:
            raise ValueError("chunk size must be positive")
        return frozenset(
            (element_index * self.element_size) // chunk_bytes
            for element_index in self.element_indices
        )


def _validate_view_bounds(storage: StorageSpec, view: ViewSpec) -> None:
    max_index = view.storage_offset
    for dimension, stride in zip(view.shape, view.stride):
        max_index += (dimension - 1) * stride
    if max_index >= storage.numel:
        raise ValueError(
            "view {!r} reaches element {} outside storage {!r} of length {}".format(
                view.name, max_index, storage.label, storage.numel
            )
        )


def build_alias_fixture(
    storage_specs: Sequence[StorageSpec], view_specs: Sequence[ViewSpec]
) -> AliasFixture:
    """Build a fixture while retaining its declarative source of truth."""

    storage_by_label = {spec.label: spec for spec in storage_specs}
    if len(storage_by_label) != len(storage_specs):
        raise ValueError("storage labels must be unique")
    if len({view.name for view in view_specs}) != len(view_specs):
        raise ValueError("view names must be unique")

    bases: Dict[str, torch.Tensor] = {}
    for ordinal, spec in enumerate(storage_specs):
        # Distinct offsets make accidental cross-storage content equality unlikely.
        bases[spec.label] = torch.arange(spec.numel, dtype=spec.dtype) + ordinal * 1000

    roots: Dict[str, torch.Tensor] = {}
    view_to_storage: Dict[str, str] = {}
    specs_by_name: Dict[str, ViewSpec] = {}
    for view in view_specs:
        storage = storage_by_label.get(view.storage_label)
        if storage is None:
            raise ValueError("view references an undeclared storage")
        _validate_view_bounds(storage, view)
        roots[view.name] = torch.as_strided(
            bases[storage.label],
            size=view.shape,
            stride=view.stride,
            storage_offset=view.storage_offset,
        )
        view_to_storage[view.name] = storage.label
        specs_by_name[view.name] = view

    return AliasFixture(
        roots=MappingProxyType(roots),
        bases=MappingProxyType(bases),
        storage_bytes=MappingProxyType(
            {spec.label: spec.nbytes for spec in storage_specs}
        ),
        view_to_storage=MappingProxyType(view_to_storage),
        view_specs=MappingProxyType(specs_by_name),
    )


def fixed_alias_fixture() -> AliasFixture:
    """Return a small adversarial fixture with overlap, holes, and two dtypes."""

    storages = (
        StorageSpec("float_storage", 32, torch.float32),
        StorageSpec("int_storage", 17, torch.int16),
    )
    views = (
        ViewSpec("full", "float_storage", 0, (32,), (1,)),
        ViewSpec("middle", "float_storage", 5, (9,), (1,)),
        ViewSpec("strided", "float_storage", 1, (8,), (3,)),
        ViewSpec("matrix", "float_storage", 2, (3, 4), (8, 2)),
        ViewSpec("int_full", "int_storage", 0, (17,), (1,)),
        ViewSpec("int_overlap", "int_storage", 2, (5,), (2,)),
    )
    return build_alias_fixture(storages, views)


def random_alias_fixture(seed: int) -> AliasFixture:
    """Generate a deterministic 1-D alias fixture for seeded property tests."""

    rng = random.Random(seed)
    dtype_choices = tuple(_DTYPE_BYTES)
    storage_specs = []
    view_specs = []
    storage_count = rng.randint(1, 4)

    for storage_index in range(storage_count):
        label = "storage_{}".format(storage_index)
        numel = rng.randint(8, 128)
        storage_specs.append(
            StorageSpec(label, numel, rng.choice(dtype_choices))
        )
        view_specs.append(ViewSpec("{}_full".format(label), label, 0, (numel,), (1,)))

        for view_index in range(rng.randint(1, 5)):
            stride = rng.randint(1, min(7, numel - 1))
            length = rng.randint(1, 1 + (numel - 1) // stride)
            largest_offset = numel - 1 - (length - 1) * stride
            offset = rng.randint(0, largest_offset)
            view_specs.append(
                ViewSpec(
                    "{}_view_{}".format(label, view_index),
                    label,
                    offset,
                    (length,),
                    (stride,),
                )
            )

    return build_alias_fixture(tuple(storage_specs), tuple(view_specs))


def _view_element_indices(view: ViewSpec) -> FrozenSet[int]:
    indices = {view.storage_offset}
    for dimension, stride in zip(view.shape, view.stride):
        indices = {
            base + coordinate * stride
            for base in indices
            for coordinate in range(dimension)
        }
    return frozenset(indices)


def plant_element_mutations(
    fixture: AliasFixture, storage_label: str, element_indices: Sequence[int]
) -> MutationTruth:
    """Mutate declared elements and return independently derived expected effects."""

    base = fixture.bases.get(storage_label)
    if base is None:
        raise ValueError("unknown storage label")
    unique_indices = frozenset(element_indices)
    if any(index < 0 or index >= base.numel() for index in unique_indices):
        raise ValueError("mutation index outside storage")

    affected_views = frozenset(
        name
        for name, view in fixture.view_specs.items()
        if view.storage_label == storage_label
        and not unique_indices.isdisjoint(_view_element_indices(view))
    )
    for index in unique_indices:
        base[index].add_(1)

    return MutationTruth(
        storage_label=storage_label,
        element_indices=unique_indices,
        element_size=_DTYPE_BYTES[base.dtype],
        affected_views=affected_views,
    )
