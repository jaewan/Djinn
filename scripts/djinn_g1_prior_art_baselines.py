"""G1: do DCP and safetensors already prevent F14's three failure modes?

Implements `experiments/djinn_g1_prior_art_baselines_v1.md`.

F14 compared against `torch.save`, which is the idiom rather than the state of
the art. This asks the harder question. Every cell is scored on three axes, and
the third one matters: **whether preventing the failure is within that system's
stated scope.** "safetensors does not provide exactly-once execution" is not a
defect of safetensors, and scoring it as one would be exactly the strawman the
F14 protocol forbids.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT_OF_SCOPE = "out_of_scope"
PREVENTS = "prevents"
FAILS_SILENTLY = "fails_silently"
FAILS_LOUDLY = "fails_loudly"
DOES_NOT_CARRY = "does_not_carry"

# Only warnings that actually pertain to the property under test count as
# "loud". DCP emits two warnings about torch.distributed being uninitialised,
# which say nothing about aliasing; scoring those as a warning about the
# property would have credited DCP with a diagnostic it never issued.
_RELEVANT = ("share", "alias", "duplicate", "same memory", "storage")


def _relevant(messages):
    return [m for m in messages if any(k in m.lower() for k in _RELEVANT)]


def _partition(tensors: dict[str, torch.Tensor]) -> list[tuple[str, ...]]:
    groups: dict[int, list[str]] = {}
    for name in sorted(tensors):
        storage = tensors[name].untyped_storage()
        if storage.nbytes() == 0:
            continue
        groups.setdefault(storage.data_ptr(), []).append(name)
    return sorted(tuple(sorted(v)) for v in groups.values())


def _aliased_structure() -> dict[str, torch.Tensor]:
    """The F14 D1b shape: a chain where each next_state IS the following state."""
    chain = [torch.full((4,), float(i)) for i in range(6)]
    flat: dict[str, torch.Tensor] = {}
    for i in range(5):
        flat[f"mem.{i}.state"] = chain[i]
        flat[f"mem.{i}.next_state"] = chain[i + 1]
    flat["current"] = chain[5]
    return flat


def d1_safetensors() -> dict[str, Any]:
    from safetensors.torch import load_file, save_file

    native = _aliased_structure()
    native_groups = len(_partition(native))
    directory = Path(tempfile.mkdtemp())
    try:
        path = directory / "s.safetensors"
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                save_file(native, str(path))
                warned = [str(w.message) for w in caught]
            restored = load_file(str(path))
            groups = len(_partition(restored))
            failed = groups != native_groups
            outcome = (PREVENTS if not failed
                       else (FAILS_LOUDLY if _relevant(warned) else FAILS_SILENTLY))
            detail = (f"saved and reloaded; {native_groups} groups -> {groups}; "
                      f"relevant warnings: {_relevant(warned)}")
        except Exception as exc:
            # safetensors refuses shared tensors by design.
            outcome, groups, failed = FAILS_LOUDLY, None, True
            detail = f"refused to save: {type(exc).__name__}: {str(exc)[:200]}"
            warned = []
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    return {"system": "safetensors", "differential": "D1b cross-component alias",
            "in_scope": True, "outcome": outcome,
            "native_groups": native_groups, "restored_groups": groups,
            "detail": detail}


def d1_dcp() -> dict[str, Any]:
    import torch.distributed.checkpoint as dcp

    native = _aliased_structure()
    native_groups = len(_partition(native))
    directory = Path(tempfile.mkdtemp())
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dcp.save({"state": dict(native)}, checkpoint_id=str(directory))
            target = {"state": {k: torch.zeros_like(v) for k, v in native.items()}}
            dcp.load(target, checkpoint_id=str(directory))
            warned = [str(w.message) for w in caught]
        restored = target["state"]
        groups = len(_partition(restored))
        values_equal = all(torch.equal(restored[k], native[k]) for k in native)
        # NOT "fails": DCP's `load` writes into tensors the CALLER allocated, so
        # the restored topology is whatever the caller built. The property is
        # simply not in the checkpoint -- the same structural fact that made the
        # nn.LSTM sub-case not fire in F14, where module construction supplied
        # the topology instead.
        outcome = PREVENTS if groups == native_groups else DOES_NOT_CARRY
        detail = (f"{native_groups} groups -> {groups}; values_equal={values_equal}. "
                  f"relevant warnings: {_relevant(warned)}. DCP loads into a "
                  "caller-allocated state dict, so topology comes from the caller "
                  "and is not carried by the format.")
    except Exception as exc:
        outcome, groups, failed = FAILS_LOUDLY, None, True
        detail = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    return {"system": "torch.distributed.checkpoint", "differential": "D1b cross-component alias",
            "in_scope": True, "outcome": outcome,
            "native_groups": native_groups, "restored_groups": groups, "detail": detail}


def d1_torch_save_single_call() -> dict[str, Any]:
    """The fair upper bound for the idiom: one save call over the whole structure."""
    native = _aliased_structure()
    native_groups = len(_partition(native))
    buffer = io.BytesIO()
    torch.save(native, buffer)
    buffer.seek(0)
    restored = torch.load(buffer)
    groups = len(_partition(restored))
    return {"system": "torch.save (single call, whole structure)",
            "differential": "D1b cross-component alias", "in_scope": True,
            "outcome": PREVENTS if groups == native_groups else FAILS_SILENTLY,
            "native_groups": native_groups, "restored_groups": groups,
            "detail": "torch.save records shared storages once WITHIN one call; "
                      "the F14 failure needed components saved separately, which "
                      "is the ordinary idiom for large checkpoints but is not "
                      "forced"}


def out_of_scope(system: str, differential: str, why: str) -> dict[str, Any]:
    return {"system": system, "differential": differential, "in_scope": False,
            "outcome": OUT_OF_SCOPE, "detail": why}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cells = [
        d1_torch_save_single_call(),
        d1_safetensors(),
        d1_dcp(),
        out_of_scope("safetensors", "D2 content-addressed identity",
                     "a tensor serialisation format, not an artefact registry; it "
                     "neither resolves nor caches models by coordinate"),
        out_of_scope("torch.distributed.checkpoint", "D2 content-addressed identity",
                     "a checkpoint reader/writer; model resolution and caching are "
                     "outside its interface"),
        out_of_scope("safetensors", "D3 exactly-once under retry",
                     "no execution semantics; it does not run transitions"),
        out_of_scope("torch.distributed.checkpoint", "D3 exactly-once under retry",
                     "no execution semantics; save/load are not transactions over "
                     "a state machine"),
    ]

    covered = [c for c in cells if c["in_scope"] and c["outcome"] == PREVENTS]
    record = {
        "schema": "djinn-g1-prior-art-v1",
        "protocol": "experiments/djinn_g1_prior_art_baselines_v1.md",
        "torch": torch.__version__,
        "systems_tested": ["torch.save", "safetensors", "torch.distributed.checkpoint"],
        "systems_not_installed": ["torchsnapshot", "orbax", "ray"],
        "cells": cells,
        "in_scope_cells": sum(1 for c in cells if c["in_scope"]),
        "in_scope_prevented": len(covered),
        "scoring_note": (
            "out_of_scope is NOT a failure. Scoring a serialisation library for "
            "lacking exactly-once execution would be the strawman the F14 "
            "protocol forbids."),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))

    width = max(len(c["system"]) for c in cells)
    for c in cells:
        print(f"{c['system']:<{width}}  {c['differential']:<34} {c['outcome']}")
        if c["in_scope"]:
            print(f"{'':<{width}}  -> {c['detail'][:150]}")
    print(f"\nin-scope cells: {record['in_scope_cells']}, "
          f"prevented by an incumbent: {record['in_scope_prevented']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
