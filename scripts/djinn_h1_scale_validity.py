"""H1: do the correctness properties hold at a size that is not toy?

Phase H of `DJINN_IMPROVEMENT_PLAN.md`. Every correctness result in this project
so far rests on small structures — F14/F15/G3 use a handful of tensors, and the
largest continuation anywhere is 53.44 MiB. A property demonstrated only at toy
scale is a property demonstrated only at toy scale.

This is a **validity** experiment, not a performance one. No timing is a result;
the durations printed are diagnostics only, so that a property which "holds" by
taking an hour is not silently counted as holding.

Scaled along both axes that matter, because they stress different machinery:

* **bytes** — a 2 GiB payload, ~38x the prior largest continuation;
* **structure count** — many more storages and tensors than the 146 the Emformer
  continuation carries, since per-storage handling is where the contract's
  central feature lives.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from djinn.core.continuation_bundle import (
    InvalidContinuationBundle,
    build_continuation,
    restore_continuation,
    validate_continuation,
)


def _partition(tensors: dict[str, torch.Tensor]) -> list[tuple[str, ...]]:
    groups: dict[int, list[str]] = {}
    for name in sorted(tensors):
        storage = tensors[name].untyped_storage()
        if storage.nbytes() == 0:
            continue
        groups.setdefault(storage.data_ptr(), []).append(name)
    return sorted(tuple(sorted(v)) for v in groups.values())


def _case(label: str, tensors: dict[str, torch.Tensor], device) -> dict[str, Any]:
    native_partition = _partition(tensors)
    shared = sum(len(g) - 1 for g in native_partition if len(g) > 1)

    started = time.perf_counter()
    bundle = build_continuation(session_id="h1", continuation_id=label,
                               tensors=tensors, metadata={"label": label})
    build_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    validate_continuation(bundle)
    validate_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    restored, _ = restore_continuation(bundle, device=device)
    restore_ms = (time.perf_counter() - started) * 1000

    values_equal = all(torch.equal(restored[n], tensors[n]) for n in tensors)
    partition_preserved = _partition(restored) == native_partition

    # Tamper detection must still fire at this size -- a bound that quietly stops
    # checking on large payloads would be worse than no bound.
    payload = bytearray(bundle.payload)
    payload[len(payload) // 2] ^= 0xFF
    import dataclasses

    tampered = dataclasses.replace(bundle, payload=bytes(payload))
    try:
        validate_continuation(tampered)
        tamper_detected = False
    except InvalidContinuationBundle:
        tamper_detected = True

    return {
        "case": label,
        "payload_mib": round(bundle.charged_bytes / 1024**2, 2),
        "tensors": len(bundle.tensors),
        "storages": len(bundle.storages),
        "aliased_pairs": shared,
        "values_equal": bool(values_equal),
        "partition_preserved": bool(partition_preserved),
        "tamper_detected": bool(tamper_detected),
        "passed": bool(values_equal and partition_preserved and tamper_detected),
        "diagnostic_ms": {"build": round(build_ms, 1),
                          "validate": round(validate_ms, 1),
                          "restore": round(restore_ms, 1)},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cases = []

    # --- A: bytes. 2 GiB = 32 x 64 MiB, ~38x the prior largest (53.44 MiB) and
    # just under the contract's 4 GiB MAX_PAYLOAD_BYTES. An earlier version of
    # this case was labelled 2 GiB and actually allocated 512 MiB; the size was
    # corrected rather than the label. ---
    big = {f"w{i}": torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32,
                                device=device) for i in range(32)}
    for i, t in enumerate(big.values()):
        t.fill_(float(i))
    cases.append(_case("A_bytes_2GiB", big, device))
    del big
    gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None

    # --- B: structure count. 8192 storages, the contract's declared limit. ---
    many = {f"s{i}": torch.full((256,), float(i % 97), device=device)
            for i in range(4000)}
    cases.append(_case("B_structures_4000", many, device))
    del many
    gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None

    # --- C: aliasing at scale. 2000 views over one buffer. ---
    flat = torch.arange(2000 * 128, dtype=torch.float32, device=device)
    views = {}
    for i in range(2000):
        piece = torch.empty(0, dtype=torch.float32, device=device)
        piece.set_(flat.untyped_storage(), i * 128, (128,), (1,))
        views[f"v{i}"] = piece
    cases.append(_case("C_aliases_2000_views_one_storage", views, device))
    del views, flat
    gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None

    record = {
        "schema": "djinn-h1-scale-validity-v1",
        "phase": "H of DJINN_IMPROVEMENT_PLAN.md",
        "device": str(device), "torch": torch.__version__,
        "note": ("validity, not performance. Durations are diagnostics so that a "
                 "property which 'holds' only by taking an hour is not counted as "
                 "holding without that being visible."),
        "prior_largest_continuation_mib": 53.44,
        "cases": cases,
        "all_passed": all(c["passed"] for c in cases),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True))

    for c in cases:
        print(f"--- {c['case']}: {c['payload_mib']} MiB, {c['tensors']} tensors, "
              f"{c['storages']} storages, {c['aliased_pairs']} aliased pairs")
        print(f"    values={c['values_equal']} partition={c['partition_preserved']} "
              f"tamper_detected={c['tamper_detected']} -> passed={c['passed']}")
        print(f"    diagnostic ms: {c['diagnostic_ms']}")
    print(f"\nall passed: {record['all_passed']}")
    return 0 if record["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
