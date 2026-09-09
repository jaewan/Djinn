#!/usr/bin/env python3
"""Emit the worker capability manifest for this PyTorch build.

Generated, not maintained: it enumerates the operators ``torch.ops.aten``
actually registers, so it tracks the pinned build. See
``djinn/frontend/core/capability_manifest.py`` for the classification rules and
for why "resolvable" and "certified" are deliberately different labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from djinn.frontend.core.capability_manifest import build_manifest
from djinn.frontend.core.universal_dispatcher import get_universal_dispatcher

# Exact overloads whose observable behavior has been measured against native
# PyTorch. Empty until scripts/asplos_compatibility_matrix.py records per-overload
# results: the matrix currently exercises operator packets and lets PyTorch pick
# the overload, which is correct dispatch but does not identify WHICH overload was
# certified. Certifying a packet would repeat the identity collapse that caused
# the original defect.
CERTIFIED_OVERLOADS: tuple[str, ...] = ()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/asplos/capability_manifest_v1.json")
    args = parser.parse_args()

    adapters = tuple(get_universal_dispatcher().special_handlers.keys())
    manifest = build_manifest(adapters=adapters, certified_names=CERTIFIED_OVERLOADS)

    payload = manifest.to_dict()
    payload["registered_adapters"] = sorted(adapters)
    payload["level_note"] = (
        "Four levels, deliberately separate. RESOLVABLE: the exact overload and "
        "schema digest resolve on the worker. TRANSPORT_ADMISSIBLE: its argument "
        "and result types are carried by the protocol; alias/mutation schemas are "
        "capped here until remote storage identity and effect ordering exist. "
        "DIFFERENTIAL_TESTED: the exact overload passed frozen native "
        "comparisons over declared input partitions. APPLICATION_CERTIFIED: every "
        "overload reached by a selected application is admissible, tested, and "
        "enforced in strict mode. Broad mode may attempt anything RESOLVABLE; "
        "ASPLOS experiments run strict over the application-certified closure. "
        "DIFFERENTIAL_TESTED and APPLICATION_CERTIFIED are zero until applications "
        "are selected -- certifying 1,920 overloads first would be an unbounded "
        "compatibility project and still would not prove correctness for every input."
    )
    payload["certification_note"] = (
        "certified == 0 is the honest current state, not an omission. The "
        "compatibility matrix measures operator packets; certification requires "
        "per-overload measurement. Until that exists, Djinn runs in broad mode "
        "and the paper may say 'measured compatibility set', not 'enforced "
        "declared subset'. Alias and mutation overloads additionally cannot be "
        "certified by name while the client IR lacks storage/effect semantics."
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["counts"], indent=2, sort_keys=True))
    print(f"adapters: {len(adapters)} -> {sorted(adapters)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
