#!/usr/bin/env python3
"""Architecture-neutral public-module phase extraction for R2 v2."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable

import torch

StorageKey = tuple[int, int, str]


def storage_key(tensor: torch.Tensor) -> StorageKey:
    storage = tensor.untyped_storage()
    return int(storage.data_ptr()), int(storage.nbytes()), str(tensor.device)


def module_storages(module: torch.nn.Module) -> set[StorageKey]:
    return {storage_key(t) for t in [*module.parameters(), *module.buffers()]}


def storage_bytes(keys: set[StorageKey]) -> int:
    return sum(key[1] for key in keys)


@dataclass(frozen=True)
class PhaseFrontier:
    modules: dict[str, torch.nn.Module]
    unique_storages: dict[str, set[StorageKey]]
    always_resident: set[StorageKey]
    total_storages: set[StorageKey]

    @property
    def names(self) -> list[str]:
        return sorted(self.modules)


def _partition(
    candidates: dict[str, torch.nn.Module], total: set[StorageKey]
) -> PhaseFrontier:
    raw = {name: module_storages(module) & total for name, module in candidates.items()}
    counts = Counter(key for keys in raw.values() for key in keys)
    shared = {key for key, count in counts.items() if count > 1}
    covered = set().union(*raw.values()) if raw else set()
    always = (total - covered) | shared
    unique = {name: keys - shared for name, keys in raw.items()}
    return PhaseFrontier(candidates, unique, always, total)


def public_phase_frontier(roots: dict[str, torch.nn.Module]) -> PhaseFrontier:
    """Apply protocol v2 section 3 without model-name or domain branches."""
    if not roots:
        return PhaseFrontier({}, {}, set(), set())
    total = set().union(*(module_storages(module) for module in roots.values()))
    if len(roots) > 1:
        candidates = {
            name: module for name, module in sorted(roots.items())
            if module_storages(module)
        }
        return _partition(candidates, total)

    prefix, current = next(iter(roots.items()))
    current_keys = module_storages(current)
    while current_keys:
        children = {
            f"{prefix}.{name}" if prefix else name: child
            for name, child in current.named_children()
            if module_storages(child)
        }
        if not children:
            return _partition({}, total)
        child_keys = {name: module_storages(child) for name, child in children.items()}
        dominant_name = max(child_keys, key=lambda name: storage_bytes(child_keys[name]))
        dominant_fraction = storage_bytes(child_keys[dominant_name]) / storage_bytes(current_keys)
        if dominant_fraction >= 0.90:
            prefix = dominant_name
            current = children[dominant_name]
            current_keys = child_keys[dominant_name]
            continue
        if len(children) < 2:
            return _partition({}, total)
        return _partition(children, total)
    return _partition({}, total)


class TemporalPhaseTrace:
    def __init__(self, frontier: PhaseFrontier):
        self.frontier = frontier
        self.events: list[dict[str, int | str]] = []
        self._clock = 0
        self._stacks: dict[str, list[int]] = {name: [] for name in frontier.modules}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self):
        for name, module in self.frontier.modules.items():
            def before(_module, _args, phase=name):
                self._clock += 1
                self._stacks[phase].append(self._clock)

            def after(_module, _args, _output, phase=name):
                self._clock += 1
                start = self._stacks[phase].pop()
                self.events.append({"phase": phase, "start": start, "end": self._clock})

            self._handles.append(module.register_forward_pre_hook(before))
            self._handles.append(module.register_forward_hook(after))
        return self

    def __exit__(self, *_):
        for handle in self._handles:
            handle.remove()

    def validation(self) -> dict[str, object]:
        executed = {str(event["phase"]) for event in self.events}
        all_executed = executed == set(self.frontier.modules)
        no_overlap = True
        for i, left in enumerate(self.events):
            for right in self.events[i + 1:]:
                if left["phase"] == right["phase"]:
                    continue
                overlaps = int(left["start"]) < int(right["end"]) and int(right["start"]) < int(left["end"])
                no_overlap &= not overlaps
        return {
            "events": self.events,
            "all_candidates_executed": all_executed,
            "candidate_intervals_nonoverlapping": no_overlap,
            "balanced_hooks": all(not stack for stack in self._stacks.values()),
        }


def evaluate_frontier(
    frontier: PhaseFrontier,
    invocations: list[Callable[[], object]],
    *,
    hbm_bytes: int,
) -> dict[str, object]:
    validations = []
    with torch.inference_mode():
        for invoke in invocations:
            with TemporalPhaseTrace(frontier) as trace:
                value = invoke()
            validations.append(trace.validation())
            del value
    accounted = frontier.always_resident | set().union(*frontier.unique_storages.values())
    exactly_accounted = accounted == frontier.total_storages
    phase_bytes = storage_bytes(frontier.always_resident) + max(
        (storage_bytes(keys) for keys in frontier.unique_storages.values()), default=0
    )
    total_bytes = storage_bytes(frontier.total_storages)
    whole_floor = hbm_bytes // total_bytes if total_bytes else 0
    phase_floor = hbm_bytes // phase_bytes if phase_bytes else 0
    phase_valid = bool(
        len(frontier.modules) >= 2
        and exactly_accounted
        and all(v["all_candidates_executed"] for v in validations)
        and all(v["candidate_intervals_nonoverlapping"] for v in validations)
        and all(v["balanced_hooks"] for v in validations)
    )
    q2 = bool(
        phase_valid
        and phase_bytes <= 0.75 * total_bytes
        and phase_floor >= whole_floor + 1
    )
    return {
        "phase_frontier": frontier.names,
        "candidate_unique_bytes": {
            name: storage_bytes(keys) for name, keys in frontier.unique_storages.items()
        },
        "always_resident_bytes": storage_bytes(frontier.always_resident),
        "total_immutable_bytes": total_bytes,
        "phase_bytes": phase_bytes,
        "whole_model_packing_floor": whole_floor,
        "phase_packing_floor": phase_floor,
        "temporal_validation": validations,
        "storage_partition_exact": exactly_accounted,
        "phase_valid": phase_valid,
        "q2_passes": q2,
    }
