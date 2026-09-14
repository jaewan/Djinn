"""Immutable Text-incidence plan between admitted regions and placement.

The plan is logical protocol state.  It contains no CUDA addresses, slots, or
Python object identities.  A worker materializes it into a local placement and
may choose resident or staged storage without changing the admitted program.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

from djinn.tensor_process.artifact import ArtifactError, ArtifactManifest


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PlacementRegion:
    ordinal: int
    stage_id: int
    program_digest: str
    logical_names: tuple[str, ...]
    storage_ids: tuple[str, ...]


@dataclass(frozen=True)
class PlacementStorage:
    storage_id: str
    physical_name: str
    region_ordinals: tuple[int, ...]
    streamable: bool


@dataclass(frozen=True)
class ArtifactPlacementPlan:
    schema: str
    manifest_digest: str
    pipeline_digest: str
    regions: tuple[PlacementRegion, ...]
    storages: tuple[PlacementStorage, ...]
    digest: str

    @classmethod
    def build(cls, *, manifest: ArtifactManifest, pipeline: Any) -> "ArtifactPlacementPlan":
        if getattr(pipeline, "manifest_digest", None) != manifest.digest:
            raise ArtifactError("placement plan pipeline manifest differs")
        specs = {item.name: item for item in manifest.tensors}
        uses: dict[str, list[int]] = {
            storage.storage_id: [] for storage in manifest.storages
        }
        used_names: set[str] = set()
        regions: list[PlacementRegion] = []
        for ordinal, stage in enumerate(pipeline.stages):
            names = tuple(global_name for _, global_name in stage.weight_bindings)
            if len(names) != len(set(names)):
                raise ArtifactError("placement plan region binds Text more than once")
            unknown = [name for name in names if name not in specs]
            if unknown:
                raise ArtifactError(f"placement plan lacks Text {unknown[0]!r}")
            storage_ids = tuple(dict.fromkeys(specs[name].storage_id for name in names))
            for storage_id in storage_ids:
                uses[storage_id].append(ordinal)
            used_names.update(names)
            regions.append(PlacementRegion(
                ordinal=ordinal,
                stage_id=stage.block_idx,
                program_digest=stage.executable.program_digest,
                logical_names=names,
                storage_ids=storage_ids,
            ))
        unused = set(specs).difference(used_names)
        if unused:
            raise ArtifactError(
                f"placement plan contains unbound Text {sorted(unused)[0]!r}"
            )
        storages = tuple(
            PlacementStorage(
                storage_id=storage.storage_id,
                physical_name=f"__djinn_text__.{storage.storage_id}",
                region_ordinals=tuple(uses[storage.storage_id]),
                # Storage used by several regions is stationary Text. Moving it
                # between stages would give one logical storage several physical
                # epochs during a single admitted transaction.
                streamable=len(uses[storage.storage_id]) == 1,
            )
            for storage in manifest.storages
        )
        body = {
            "schema": "djinn.artifact-placement-plan/v1",
            "manifest": manifest.digest,
            "pipeline": pipeline.program_digest,
            "regions": [region.__dict__ for region in regions],
            "storages": [storage.__dict__ for storage in storages],
        }
        return cls(
            schema=body["schema"], manifest_digest=manifest.digest,
            pipeline_digest=pipeline.program_digest,
            regions=tuple(regions), storages=storages, digest=_digest(body),
        )

    @classmethod
    def build_named(
        cls, *, manifest: ArtifactManifest, program_digest: str,
    ) -> "ArtifactPlacementPlan":
        """Build the single-region plan for a named whole-step executable."""

        if type(program_digest) is not str or len(program_digest) != 64:
            raise ArtifactError("named placement requires a SHA-256 program digest")
        try:
            bytes.fromhex(program_digest)
        except ValueError as exc:
            raise ArtifactError(
                "named placement requires a SHA-256 program digest"
            ) from exc
        if program_digest != program_digest.lower():
            raise ArtifactError("named placement program digest is not canonical")
        names = tuple(spec.name for spec in manifest.tensors)
        storage_ids = tuple(storage.storage_id for storage in manifest.storages)
        region = PlacementRegion(
            ordinal=0, stage_id=0, program_digest=program_digest,
            logical_names=names, storage_ids=storage_ids,
        )
        storages = tuple(
            PlacementStorage(
                storage_id=storage.storage_id,
                physical_name=f"__djinn_text__.{storage.storage_id}",
                region_ordinals=(0,), streamable=True,
            )
            for storage in manifest.storages
        )
        body = {
            "schema": "djinn.artifact-placement-plan/v1",
            "manifest": manifest.digest,
            "pipeline": program_digest,
            "regions": [region.__dict__],
            "storages": [storage.__dict__ for storage in storages],
        }
        return cls(
            schema=body["schema"], manifest_digest=manifest.digest,
            pipeline_digest=program_digest, regions=(region,),
            storages=storages, digest=_digest(body),
        )

    def physical_blocks(self) -> tuple[tuple[str, tuple[str, ...], bool], ...]:
        """Return deterministic receiver blocks in program order.

        Exclusive storage used by one region forms that region's stageable
        block. Cross-region storage is grouped in one mandatory-resident block.
        """

        by_storage = {storage.storage_id: storage for storage in self.storages}
        blocks: list[tuple[str, tuple[str, ...], bool]] = []
        assigned: set[str] = set()
        for region in self.regions:
            names = tuple(
                by_storage[storage_id].physical_name
                for storage_id in region.storage_ids
                if by_storage[storage_id].streamable
            )
            if names:
                blocks.append((f"region:{region.ordinal}", names, True))
                assigned.update(region.storage_ids)
        shared = tuple(
            storage.physical_name for storage in self.storages
            if not storage.streamable
        )
        if shared:
            blocks.append(("shared", shared, False))
            assigned.update(
                storage.storage_id for storage in self.storages
                if not storage.streamable
            )
        if assigned != {storage.storage_id for storage in self.storages}:
            raise ArtifactError("placement plan did not assign every storage")
        return tuple(blocks)


__all__ = ["ArtifactPlacementPlan", "PlacementRegion", "PlacementStorage"]
