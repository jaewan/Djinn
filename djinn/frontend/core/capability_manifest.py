"""Worker capability manifest: which operator schemas can actually be executed.

Djinn's aspiration is capture-all: ``__torch_dispatch__`` sees essentially the
whole ATen stream, and narrowing that with a hand-curated allowlist would throw
away the project's main advantage. But capturing an operation and executing it
remotely with PyTorch-equivalent semantics are different questions, and the
paper's claim is about the second.

This module answers the second question from data rather than from a maintained
list. It enumerates the operators actually registered in the worker's pinned
PyTorch build, reads each one's canonical schema, and classifies it by what the
schema says about aliasing and mutation:

``EXACT_GENERIC``
    No alias or mutation annotations. Resolve exactly, invoke once, return.
``EXACT_WITH_ALIAS_TRACKING``
    The schema declares an alias relationship (``Tensor(a)``). The result shares
    storage with an input, so alias topology must survive the boundary.
``EXACT_WITH_MUTATION``
    The schema declares a write (``Tensor(a!)``). The operation mutates an
    input, so the mutation must be published back.
``SPECIAL_ADAPTER``
    A registered adapter owns this operator because generic dispatch cannot
    express its argument form or output structure.
``OPAQUE_UNSUPPORTED``
    Not resolvable in this build.

Two modes follow, and the distinction is what keeps the paper's claim honest:

* **broad** -- attempt any exactly resolvable operator and propagate its real
  behavior. This is how coverage is discovered, and it is the default.
* **certified** -- admit only operators whose observable behavior has been
  measured against native PyTorch by
  ``scripts/asplos_compatibility_matrix.py``. The ASPLOS claim concerns
  certified mode.

"Resolvable" is therefore never the same as "certified", and this module keeps
the two labels apart so prose cannot quietly merge them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import torch

from .operator_identity import OperatorIdentity, schema_hash

__all__ = [
    "CapabilityClass",
    "CapabilityLevel",
    "transport_admissible",
    "CapabilityEntry",
    "CapabilityManifest",
    "build_manifest",
    "load_manifest",
]


class CapabilityLevel:
    """How far an operator has been taken toward being usable in a paper claim.

    The levels are cumulative and deliberately separate, because collapsing them
    is how "1,920 operators resolve" would become "1,920 operators are known
    correct". Certifying all of them before selecting applications would be an
    unbounded PyTorch-compatibility project and still would not prove correctness
    for every input.

    ``RESOLVABLE``
        The exact overload and its schema digest resolve on the worker.
``TRANSPORT_ADMISSIBLE``
        Its argument and result types are carried by Djinn's protocol. For
        aliasing/mutating schemas this is the maximum current level: recognizing
        the schema category is not the same as preserving remote storage/effects.
    ``DIFFERENTIAL_TESTED``
        The exact overload passed frozen native comparisons over declared input
        partitions.
    ``APPLICATION_CERTIFIED``
        Every overload reached by a selected application is admissible, tested,
        and enforced in strict mode.

    Broad mode may attempt anything ``RESOLVABLE``. ASPLOS experiments run in
    strict mode over the application-certified closure. Alias and mutation
    overloads cannot enter that closure until a storage/effect implementation
    replaces the current fail-closed cap.
    """

    NONE = "NONE"
    RESOLVABLE = "RESOLVABLE"
    TRANSPORT_ADMISSIBLE = "TRANSPORT_ADMISSIBLE"
    DIFFERENTIAL_TESTED = "DIFFERENTIAL_TESTED"
    APPLICATION_CERTIFIED = "APPLICATION_CERTIFIED"

    ORDER = (
        NONE,
        RESOLVABLE,
        TRANSPORT_ADMISSIBLE,
        DIFFERENTIAL_TESTED,
        APPLICATION_CERTIFIED,
    )

    @classmethod
    def rank(cls, level: str) -> int:
        return cls.ORDER.index(level)

    @classmethod
    def at_least(cls, level: str, required: str) -> bool:
        return cls.rank(level) >= cls.rank(required)


#: Schema types Djinn's wire protocol carries. Anything outside this set makes an
#: operator inadmissible regardless of whether it resolves: a `Generator` or a
#: `Storage` argument has no representation at the boundary, and guessing one is
#: the semantic substitution this whole layer exists to prevent.
TRANSPORTABLE_TYPES = frozenset({
    "Tensor", "Tensor[]", "Scalar", "ScalarType", "Device", "Layout",
    "MemoryFormat", "int", "int[]", "float", "float[]", "bool", "bool[]",
    "str", "SymInt", "SymInt[]", "Dimname", "Dimname[]", "None",
})

#: Types that are known NOT to be transportable. Listed explicitly so a schema
#: containing one is refused for a stated reason rather than by omission.
UNTRANSPORTABLE_TYPES = frozenset({
    "Generator", "Storage", "Stream", "Any", "QScheme", "ConstQuantizerPtr",
})


def _schema_types(schema_str: str) -> set[str]:
    """Extract bare type tokens from a canonical schema string."""
    import re

    body = schema_str[schema_str.index("(") + 1:] if "(" in schema_str else schema_str
    tokens = set()
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\[\])?", body):
        tokens.add(raw)
    return tokens


def transport_admissible(schema_str: str) -> tuple[bool, str]:
    """Can Djinn's protocol carry this schema's arguments and results?"""
    tokens = _schema_types(schema_str)
    blocked = sorted(tokens & UNTRANSPORTABLE_TYPES)
    if blocked:
        return False, f"schema references untransportable type(s): {', '.join(blocked)}"
    return True, "all referenced types are carried by the protocol"


class CapabilityClass:
    EXACT_GENERIC = "EXACT_GENERIC"
    EXACT_WITH_ALIAS_TRACKING = "EXACT_WITH_ALIAS_TRACKING"
    EXACT_WITH_MUTATION = "EXACT_WITH_MUTATION"
    SPECIAL_ADAPTER = "SPECIAL_ADAPTER"
    OPAQUE_UNSUPPORTED = "OPAQUE_UNSUPPORTED"


@dataclass(frozen=True)
class CapabilityEntry:
    qualified_name: str
    schema: str
    schema_digest: str
    capability_class: str
    certified: bool = False
    level: str = CapabilityLevel.RESOLVABLE
    admissibility_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "qualified_name": self.qualified_name,
            "schema": self.schema,
            "schema_digest": self.schema_digest,
            "capability_class": self.capability_class,
            "certified": self.certified,
            "level": self.level,
            "admissibility_reason": self.admissibility_reason,
        }


@dataclass
class CapabilityManifest:
    torch_version: str
    entries: dict[str, CapabilityEntry] = field(default_factory=dict)

    def resolvable(self, qualified_name: str) -> bool:
        return qualified_name in self.entries

    def certified(self, qualified_name: str) -> bool:
        entry = self.entries.get(qualified_name)
        return bool(entry and entry.certified)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for entry in self.entries.values():
            out[entry.capability_class] = out.get(entry.capability_class, 0) + 1
        out["certified"] = sum(1 for e in self.entries.values() if e.certified)
        out["total"] = len(self.entries)
        return out

    def level_counts(self) -> dict[str, int]:
        out = {level: 0 for level in CapabilityLevel.ORDER}
        for entry in self.entries.values():
            out[entry.level] = out.get(entry.level, 0) + 1
        return out

    def level_of(self, qualified_name: str) -> str:
        entry = self.entries.get(qualified_name)
        return entry.level if entry else CapabilityLevel.NONE

    def admits(self, qualified_name: str, required_level: str) -> bool:
        return CapabilityLevel.at_least(self.level_of(qualified_name), required_level)

    def to_dict(self) -> dict:
        return {
            "schema": "djinn-capability-manifest-v1",
            "torch_version": self.torch_version,
            "counts": self.counts(),
            "level_counts": self.level_counts(),
            "entries": {k: v.to_dict() for k, v in sorted(self.entries.items())},
        }


def _classify(schema_str: str, name: str, adapters: Iterable[str]) -> str:
    # Alias/mutation annotations live in the argument and return types:
    # `Tensor(a)` aliases, `Tensor(a!)` is written to.
    #
    # These checks deliberately precede SPECIAL_ADAPTER. An adapter can normalize
    # an argument representation; it cannot erase a schema's storage/effect
    # contract. Letting an adapter label win here would allow a mutating overload
    # to bypass the fail-closed certification cap below.
    if "!" in schema_str:
        return CapabilityClass.EXACT_WITH_MUTATION
    if "(a)" in schema_str or "(b)" in schema_str:
        return CapabilityClass.EXACT_WITH_ALIAS_TRACKING
    if name in set(adapters):
        return CapabilityClass.SPECIAL_ADAPTER
    return CapabilityClass.EXACT_GENERIC


def build_manifest(
    *,
    namespace: str = "aten",
    adapters: Iterable[str] = (),
    certified_names: Iterable[str] = (),
    differential_tested: Iterable[str] = (),
    application_certified: Iterable[str] = (),
    limit: int | None = None,
) -> CapabilityManifest:
    """Enumerate the operators this PyTorch build actually registers.

    Generated from ``torch.ops.<namespace>``, so it tracks the pinned build
    rather than a document someone has to remember to update.
    """
    certified = set(certified_names)
    tested = set(differential_tested)
    app_certified = set(application_certified)
    adapter_names = set(adapters)
    manifest = CapabilityManifest(torch_version=torch.__version__)

    ops_ns = getattr(torch.ops, namespace, None)
    if ops_ns is None:
        return manifest

    seen = 0
    for packet_name in sorted(dir(ops_ns)):
        if packet_name.startswith("_"):
            continue
        packet = getattr(ops_ns, packet_name, None)
        overloads = getattr(packet, "overloads", None)
        if overloads is None:
            continue
        try:
            overload_names = list(overloads())
        except Exception:  # noqa: BLE001 - enumeration must not fail the manifest
            continue

        for overload_name in overload_names:
            overload = getattr(packet, overload_name, None)
            schema_obj = getattr(overload, "_schema", None)
            if schema_obj is None:
                continue
            schema_str = str(schema_obj)
            qualified = f"{namespace}::{packet_name}.{overload_name}"

            admissible, reason = transport_admissible(schema_str)
            capability_class = _classify(schema_str, packet_name, adapter_names)
            storage_effect_unsafe = capability_class in {
                CapabilityClass.EXACT_WITH_ALIAS_TRACKING,
                CapabilityClass.EXACT_WITH_MUTATION,
            }
            if not admissible:
                level = CapabilityLevel.RESOLVABLE
            elif storage_effect_unsafe:
                # H-LT1 demonstrated that the current client IR has neither
                # remote storage identity nor effect ordering. A caller-provided
                # list of "tested" names must not promote an overload past that
                # architectural fact. Keep it discoverable in broad mode and
                # transport-admissible for a future storage/effect implementation,
                # but fail closed in every claim-bearing strict level.
                level = CapabilityLevel.TRANSPORT_ADMISSIBLE
                reason = (
                    reason
                    + "; application certification blocked: remote storage/view "
                      "identity and mutation effect ordering are not implemented"
                )
            elif qualified in app_certified:
                level = CapabilityLevel.APPLICATION_CERTIFIED
            elif qualified in tested:
                level = CapabilityLevel.DIFFERENTIAL_TESTED
            else:
                level = CapabilityLevel.TRANSPORT_ADMISSIBLE

            manifest.entries[qualified] = CapabilityEntry(
                qualified_name=qualified,
                schema=schema_str,
                schema_digest=schema_hash(schema_str),
                capability_class=capability_class,
                # Certification is per EXACT overload. Certifying every overload
                # of `aten::add` because `aten::add.Tensor` was measured would
                # be the same collapse of identity that caused the original
                # dispatch defect, so packet-level names do not certify.
                certified=(qualified in certified and not storage_effect_unsafe),
                level=level,
                admissibility_reason=reason,
            )
            seen += 1
            if limit is not None and seen >= limit:
                return manifest
    return manifest


def load_manifest(path: str | Path) -> CapabilityManifest:
    payload = json.loads(Path(path).read_text())
    manifest = CapabilityManifest(torch_version=payload["torch_version"])
    for key, entry in payload["entries"].items():
        manifest.entries[key] = CapabilityEntry(
            qualified_name=entry["qualified_name"],
            schema=entry["schema"],
            schema_digest=entry["schema_digest"],
            capability_class=entry["capability_class"],
            certified=entry.get("certified", False),
            level=entry.get("level", CapabilityLevel.RESOLVABLE),
            admissibility_reason=entry.get("admissibility_reason", ""),
        )
    return manifest
